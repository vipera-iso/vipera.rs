//! The completion endpoints: `POST /v1/chat/completions` and `POST /v1/completions`, plus the
//! request-shaping between a JSON body and the engine — messages, sampling knobs, stop sequences,
//! logprobs, and the hand-off of a queued turn to the scheduler.

use std::sync::mpsc::{self, RecvTimeoutError};
use std::time::{Duration, Instant};

use vipera_errors::ViperaError;
use vipera_runtime::Generation;
use vipera_sampler::{Grammar, GrammarState, MAX_LOGIT_BIAS, SamplerConfig};
use vipera_tokenizer::{ChatMessage, Tokenizer};

use crate::http::{
    CORS_HEADERS, Request, Transport, now_seconds, request_id, respond, respond_error, sse,
};
use crate::json::{Json, quote, stringify};
use crate::serve::{EVENT_QUEUE_CAPACITY, Event, MAX_CHOICES, MAX_STOP_SEQUENCES, Served};

/// Delimiters a model uses to mark a tool call in generated text. Only the text between a complete
/// pair is treated as a call; an unclosed tag is held back from the content stream until it closes.
const TOOL_CALL_OPEN: &str = "<|tool_call|>";
const TOOL_CALL_CLOSE: &str = "<|/tool_call|>";
const MAX_TOOLS: usize = 64;
const MAX_TOOL_NAME_LEN: usize = 64;

/// One parsed tool call in OpenAI's response shape.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ToolCall {
    id: String,
    name: String,
    /// JSON-encoded object, as a string: OpenAI's `function.arguments`.
    arguments: String,
}

pub(crate) fn chat(
    served: &Served,
    stream: &mut dyn Transport,
    request: &Request,
    started: Instant,
) -> std::io::Result<u16> {
    let body = match std::str::from_utf8(&request.body) {
        Ok(text) => text,
        Err(_) => {
            respond_error(stream, 400, "invalid_request", "body is not UTF-8")?;
            return Ok(400);
        }
    };
    let parsed = match Json::parse(body) {
        Ok(value) => value,
        Err(error) => {
            respond_error(stream, 400, "invalid_request", &error)?;
            return Ok(400);
        }
    };
    if let Some(model) = parsed.get("model").and_then(Json::as_str)
        && model != served.model
    {
        respond_error(
            stream,
            404,
            "model_not_found",
            &format!("no model named {model:?}"),
        )?;
        return Ok(404);
    }

    let messages = match messages_of(&parsed) {
        Ok(messages) => messages,
        Err(message) => {
            respond_error(stream, 400, "invalid_request", &message)?;
            return Ok(400);
        }
    };
    let with_tools = match tools_of(&parsed) {
        Ok(enabled) => enabled,
        Err(message) => {
            respond_error(stream, 400, "invalid_request", &message)?;
            return Ok(400);
        }
    };
    let streaming = parsed
        .get("stream")
        .and_then(Json::as_bool)
        .unwrap_or(false);
    let include_usage = include_usage_of(&parsed);

    let ids = match served.tokenizer.encode_chat(&messages, true) {
        Ok(ids) => ids,
        // A conversation this build cannot render (no user turn, a template it does not know) is
        // the caller's mistake, so the status follows the error's kind rather than being 500 just
        // because the failure surfaced inside the engine.
        Err(error) => {
            let (status, code) = map_engine_error(&error);
            respond_error(stream, status, code, &error.to_string())?;
            return Ok(status);
        }
    };
    if ids.len() >= served.context_length {
        respond_error(
            stream,
            422,
            "context_too_long",
            &format!(
                "prompt is {} tokens but the context holds {}",
                ids.len(),
                served.context_length
            ),
        )?;
        return Ok(422);
    }

    let remaining = (served.context_length - ids.len()) as u32;
    let requested = parsed
        .get("max_tokens")
        .and_then(Json::as_u32)
        .unwrap_or(256)
        .max(1);
    let max_tokens = requested.min(remaining);
    let sampler = match sampler_of(&parsed) {
        Ok(sampler) => sampler,
        Err(message) => {
            respond_error(stream, 400, "invalid_request", &message)?;
            return Ok(400);
        }
    };
    let stops = match stop_sequences_of(&parsed) {
        Ok(stops) => stops,
        Err(message) => {
            respond_error(stream, 400, "invalid_request", &message)?;
            return Ok(400);
        }
    };
    let format = match response_format_of(&parsed) {
        Ok(format) => format,
        Err(message) => {
            respond_error(stream, 400, "invalid_request", &message)?;
            return Ok(400);
        }
    };
    // Only the loose `json_object` mode needs the whole reply before it can be checked. A schema
    // carries a grammar, so its chunks can be checked as they arrive and streaming is allowed.
    if format.json_object && streaming {
        respond_error(
            stream,
            400,
            "invalid_request",
            "response_format json_object needs stream: false",
        )?;
        return Ok(400);
    }
    let wants_logprobs = parsed
        .get("logprobs")
        .and_then(Json::as_bool)
        .unwrap_or(false);
    let top_n = parsed
        .get("top_logprobs")
        .and_then(Json::as_u32)
        .unwrap_or(0) as usize;
    if top_n > 5 {
        respond_error(stream, 400, "invalid_request", "top_logprobs is at most 5")?;
        return Ok(400);
    }
    if top_n > 0 && !wants_logprobs {
        respond_error(
            stream,
            400,
            "invalid_request",
            "top_logprobs needs logprobs: true",
        )?;
        return Ok(400);
    }
    let call_prefix = request_id();
    let id = format!("chatcmpl-{call_prefix}");
    let created = now_seconds();
    let n = match choices_of(&parsed) {
        Ok(n) => n,
        Err(message) => {
            respond_error(stream, 400, "invalid_request", &message)?;
            return Ok(400);
        }
    };
    if streaming && n > 1 {
        respond_error(
            stream,
            400,
            "invalid_request",
            "n greater than 1 needs stream: false",
        )?;
        return Ok(400);
    }
    let mut turns = match attach_turns(
        served,
        &ids,
        max_tokens,
        sampler,
        n,
        TurnFlags {
            logprobs: wants_logprobs,
            top_n,
            streaming,
        },
    ) {
        Ok(turns) => turns,
        Err((status, code, message)) => {
            respond_error(stream, status, code, &message)?;
            return Ok(status);
        }
    };

    if streaming {
        let (sequence, receiver) = turns.remove(0);
        write!(
            stream,
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n{CORS_HEADERS}\
             Cache-Control: no-cache\r\nConnection: close\r\n\r\n"
        )?;
        let mut seen: Vec<u32> = Vec::new();
        let mut shown = String::new();
        let mut schema_state = grammar_state_of(&format);
        let mut emitted_calls = 0usize;
        let mut first = true;
        let mut disconnected = false;
        let mut stopped = false;
        let mut finished: Option<Generation> = None;
        let mut failure: Option<String> = None;
        for event in receiver {
            let (token, logprob, top) = match event {
                Event::Token {
                    token,
                    logprob,
                    top_logprobs,
                } => (token, logprob, top_logprobs),
                Event::Finished(generation) => {
                    finished = Some(*generation);
                    break;
                }
                Event::Failed(message) => {
                    failure = Some(message);
                    break;
                }
            };
            seen.push(token);
            let Ok(decoded) = served.tokenizer.decode(&seen) else {
                continue;
            };
            let (visible, calls) = match tool_view(&decoded, with_tools, &call_prefix) {
                Ok(view) => view,
                Err(message) => {
                    failure = Some(message);
                    break;
                }
            };
            if !visible.starts_with(shown.as_str()) {
                continue;
            }
            // A stop sequence may arrive across token boundaries, so search the text decoded so far
            // and emit only what precedes it. The held-back tail is what keeps a stop from leaking
            // out one token at a time. The same tail rule holds a partial tool-call tag back from
            // the content stream until it is known to be a tag rather than ordinary text.
            let safe_end = if with_tools {
                hold_tool_tag_prefix(&visible)
            } else {
                visible.len()
            };
            let stop_at = stops
                .iter()
                .filter_map(|stop| visible[..safe_end].find(stop))
                .min();
            let cut = match stop_at {
                Some(at) => {
                    stopped = true;
                    at
                }
                None => emit_boundary(&visible[..safe_end], shown.len(), &stops, false),
            };
            if cut > shown.len() {
                let delta = &visible[shown.len()..cut];
                if !advance_grammar(&mut schema_state, delta) {
                    failure =
                        Some("model output does not match the requested JSON schema".to_owned());
                    break;
                }
                let entry = logprob
                    .map(|logprob| stream_logprob_json(&served.tokenizer, delta, logprob, &top));
                let frame = chunk(
                    &id,
                    created,
                    &served.model,
                    Some(delta),
                    None,
                    entry.as_deref(),
                );
                if sse(stream, &frame).is_err() {
                    // The client is gone: stop the turn instead of generating into a dead socket.
                    disconnected = true;
                    break;
                }
                if first {
                    first = false;
                    if let Ok(mut metrics) = served.metrics.lock() {
                        metrics.time_to_first_token(started.elapsed().as_secs_f64());
                    }
                }
                shown.push_str(delta);
                if let Ok(mut metrics) = served.metrics.lock() {
                    metrics.tokens_generated(1);
                }
            }
            if calls.len() > emitted_calls {
                let frame = tool_delta_chunk(
                    &id,
                    created,
                    &served.model,
                    emitted_calls,
                    &calls[emitted_calls..],
                );
                if sse(stream, &frame).is_err() {
                    disconnected = true;
                    break;
                }
                emitted_calls = calls.len();
            }
            if stopped {
                break;
            }
        }
        if (disconnected || stopped)
            && let Ok(mut engine) = served.engine.lock()
        {
            let _ = engine.cancel(sequence);
        }
        served.router.unregister(sequence);
        if let Ok(mut engine) = served.engine.lock() {
            let _ = engine.release(sequence);
        }
        if disconnected {
            let _ = stream.flush();
            return Ok(200);
        }
        if let Some(message) = failure.take() {
            let _ = sse(stream, &format!(r#"{{"error":{}}}"#, quote(&message)));
            let _ = sse(stream, "[DONE]");
            let _ = stream.flush();
            return Ok(200);
        }
        if stopped {
            let frame = chunk(&id, created, &served.model, None, Some("stop"), None);
            let _ = sse(stream, &frame);
            if include_usage {
                let usage = usage_chunk(
                    &id,
                    created,
                    &served.model,
                    "chat.completion.chunk",
                    ids.len(),
                    seen.len(),
                );
                let _ = sse(stream, &usage);
            }
            let _ = sse(stream, "[DONE]");
            let _ = stream.flush();
            return Ok(200);
        }
        let Some(finished) = finished else {
            let _ = stream.flush();
            return Ok(200);
        };
        // Anything held back because it was not a complete string yet: a partial stop or tool tag.
        if let Ok(decoded) = served.tokenizer.decode(&finished.tokens) {
            match tool_view(&decoded, with_tools, &call_prefix) {
                Ok((visible, calls)) => {
                    if visible.starts_with(shown.as_str()) && visible.len() > shown.len() {
                        let tail = &visible[shown.len()..];
                        if !advance_grammar(&mut schema_state, tail) {
                            failure = Some(
                                "model output does not match the requested JSON schema".to_owned(),
                            );
                        } else {
                            let _ = sse(
                                stream,
                                &chunk(&id, created, &served.model, Some(tail), None, None),
                            );
                        }
                    }
                    if calls.len() > emitted_calls {
                        let _ = sse(
                            stream,
                            &tool_delta_chunk(
                                &id,
                                created,
                                &served.model,
                                emitted_calls,
                                &calls[emitted_calls..],
                            ),
                        );
                        emitted_calls = calls.len();
                    }
                }
                Err(message) => failure = Some(message),
            }
        }
        if let Some(message) = failure.take() {
            let _ = sse(stream, &format!(r#"{{"error":{}}}"#, quote(&message)));
            let _ = sse(stream, "[DONE]");
            let _ = stream.flush();
            return Ok(200);
        }
        if emitted_calls == 0
            && schema_state
                .as_ref()
                .is_some_and(|state| !state.is_complete())
        {
            failure = Some("JSON schema output ended before the object was complete".to_owned());
        }
        if let Some(message) = failure.take() {
            let _ = sse(stream, &format!(r#"{{"error":{}}}"#, quote(&message)));
            let _ = sse(stream, "[DONE]");
            let _ = stream.flush();
            return Ok(200);
        }
        let reason = if emitted_calls > 0 {
            "tool_calls"
        } else {
            finish_reason(&finished.finish)
        };
        let final_frame = chunk(&id, created, &served.model, None, Some(reason), None);
        let _ = sse(stream, &final_frame);
        if include_usage {
            let usage = usage_chunk(
                &id,
                created,
                &served.model,
                "chat.completion.chunk",
                ids.len(),
                finished.tokens.len(),
            );
            let _ = sse(stream, &usage);
        }
        let _ = sse(stream, "[DONE]");
        let _ = stream.flush();
        return Ok(200);
    }

    let prompt_tokens = ids.len();
    let mut completion_tokens = 0usize;
    let mut index = 0usize;
    let mut choices = String::new();
    while !turns.is_empty() {
        let (sequence, receiver) = turns.remove(0);
        let generation = match wait_turn(served, stream, sequence, &receiver) {
            TurnEnd::Finished(generation) => {
                release_sequence(served, sequence);
                generation
            }
            TurnEnd::Failed(message) => {
                release_sequence(served, sequence);
                for (sequence, _) in turns.drain(..) {
                    release_sequence(served, sequence);
                }
                respond_error(stream, 500, "internal_error", &message)?;
                return Ok(500);
            }
            TurnEnd::Ended => {
                release_sequence(served, sequence);
                for (sequence, _) in turns.drain(..) {
                    release_sequence(served, sequence);
                }
                respond_error(
                    stream,
                    500,
                    "internal_error",
                    "the turn ended without a generation",
                )?;
                return Ok(500);
            }
            // Half-closed peer: this turn is cancelled and released; stop the rest and answer
            // nothing — there is no reader left.
            TurnEnd::Disconnected => {
                for (sequence, _) in turns.drain(..) {
                    cancel_sequence(served, sequence);
                }
                return Ok(200);
            }
        };
        let decoded = served
            .tokenizer
            .decode(&generation.tokens)
            .unwrap_or_default();
        let (visible, calls) = match tool_view(&decoded, with_tools, &call_prefix) {
            Ok(view) => view,
            Err(message) => {
                for (sequence, _) in turns.drain(..) {
                    release_sequence(served, sequence);
                }
                respond_error(stream, 422, "invalid_tool_call", &message)?;
                return Ok(422);
            }
        };
        let (text, stopped) = without_stop(&visible, &stops);
        if format.is_json() && calls.is_empty() && !valid_json_output(&format, text) {
            for (sequence, _) in turns.drain(..) {
                release_sequence(served, sequence);
            }
            let message = if format.grammar.is_some() {
                "model output does not match the requested JSON schema"
            } else {
                "model output is not a valid JSON object"
            };
            respond_error(stream, 422, "invalid_json_output", message)?;
            return Ok(422);
        }
        let reason = if !calls.is_empty() {
            "tool_calls"
        } else if stopped {
            "stop"
        } else {
            finish_reason(&generation.finish)
        };
        completion_tokens += generation.tokens.len();
        let choice_logprobs = if wants_logprobs {
            logprobs_json(
                &served.tokenizer,
                &generation.tokens,
                &generation.logprobs,
                &generation.top_logprobs,
                text,
            )
        } else {
            "null".to_owned()
        };
        let message = assistant_message(text, &calls);
        if !choices.is_empty() {
            choices.push(',');
        }
        choices.push_str(&format!(
            r#"{{"index":{},"message":{message},"logprobs":{choice_logprobs},"finish_reason":{}}}"#,
            index,
            quote(reason)
        ));
        index += 1;
    }
    let body = format!(
        r#"{{"id":{},"object":"chat.completion","created":{created},"model":{},"choices":[{choices}],"usage":{{"prompt_tokens":{prompt_tokens},"completion_tokens":{completion_tokens},"total_tokens":{}}}}}"#,
        quote(&id),
        quote(&served.model),
        prompt_tokens + completion_tokens
    );
    respond(stream, 200, "OK", "application/json", &body)?;
    if let Ok(mut metrics) = served.metrics.lock() {
        metrics.tokens_generated(completion_tokens as u64);
    }
    Ok(200)
}

/// `POST /v1/completions`: the legacy text endpoint, with the same sampling, stop and streaming
/// behaviour as chat.
pub(crate) fn completions(
    served: &Served,
    stream: &mut dyn Transport,
    request: &Request,
    started: Instant,
) -> std::io::Result<u16> {
    let body = match std::str::from_utf8(&request.body) {
        Ok(text) => text,
        Err(_) => {
            respond_error(stream, 400, "invalid_request", "body is not UTF-8")?;
            return Ok(400);
        }
    };
    let parsed = match Json::parse(body) {
        Ok(value) => value,
        Err(error) => {
            respond_error(stream, 400, "invalid_request", &error)?;
            return Ok(400);
        }
    };
    if let Some(model) = parsed.get("model").and_then(Json::as_str)
        && model != served.model
    {
        respond_error(
            stream,
            404,
            "model_not_found",
            &format!("no model named {model:?}"),
        )?;
        return Ok(404);
    }
    let Some(prompt) = parsed.get("prompt").and_then(Json::as_str) else {
        respond_error(stream, 400, "invalid_request", "prompt must be a string")?;
        return Ok(400);
    };
    let ids = match served.tokenizer.encode(prompt) {
        Ok(ids) => ids,
        // Text the vocabulary cannot encode is the caller's input, not a server fault.
        Err(error) => {
            let (status, code) = map_engine_error(&error);
            respond_error(stream, status, code, &error.to_string())?;
            return Ok(status);
        }
    };
    if ids.is_empty() {
        respond_error(stream, 400, "invalid_request", "prompt must not be empty")?;
        return Ok(400);
    }
    if ids.len() >= served.context_length {
        respond_error(
            stream,
            422,
            "context_too_long",
            &format!(
                "prompt is {} tokens but the context holds {}",
                ids.len(),
                served.context_length
            ),
        )?;
        return Ok(422);
    }

    let remaining = (served.context_length - ids.len()) as u32;
    let requested = parsed
        .get("max_tokens")
        .and_then(Json::as_u32)
        .unwrap_or(256)
        .max(1);
    let max_tokens = requested.min(remaining);
    let sampler = match sampler_of(&parsed) {
        Ok(sampler) => sampler,
        Err(message) => {
            respond_error(stream, 400, "invalid_request", &message)?;
            return Ok(400);
        }
    };
    let stops = match stop_sequences_of(&parsed) {
        Ok(stops) => stops,
        Err(message) => {
            respond_error(stream, 400, "invalid_request", &message)?;
            return Ok(400);
        }
    };
    let streaming = parsed
        .get("stream")
        .and_then(Json::as_bool)
        .unwrap_or(false);
    let include_usage = include_usage_of(&parsed);
    let format = match response_format_of(&parsed) {
        Ok(format) => format,
        Err(message) => {
            respond_error(stream, 400, "invalid_request", &message)?;
            return Ok(400);
        }
    };
    // Only the loose `json_object` mode needs the whole reply before it can be checked. A schema
    // carries a grammar, so its chunks can be checked as they arrive and streaming is allowed.
    if format.json_object && streaming {
        respond_error(
            stream,
            400,
            "invalid_request",
            "response_format json_object needs stream: false",
        )?;
        return Ok(400);
    }
    let wants_logprobs = parsed
        .get("logprobs")
        .and_then(Json::as_bool)
        .unwrap_or(false);
    let top_n = parsed
        .get("top_logprobs")
        .and_then(Json::as_u32)
        .unwrap_or(0) as usize;
    if top_n > 5 {
        respond_error(stream, 400, "invalid_request", "top_logprobs is at most 5")?;
        return Ok(400);
    }
    if top_n > 0 && !wants_logprobs {
        respond_error(
            stream,
            400,
            "invalid_request",
            "top_logprobs needs logprobs: true",
        )?;
        return Ok(400);
    }
    let id = format!("cmpl-{}", request_id());
    let created = now_seconds();
    let n = match choices_of(&parsed) {
        Ok(n) => n,
        Err(message) => {
            respond_error(stream, 400, "invalid_request", &message)?;
            return Ok(400);
        }
    };
    if streaming && n > 1 {
        respond_error(
            stream,
            400,
            "invalid_request",
            "n greater than 1 needs stream: false",
        )?;
        return Ok(400);
    }
    let mut turns = match attach_turns(
        served,
        &ids,
        max_tokens,
        sampler,
        n,
        TurnFlags {
            logprobs: wants_logprobs,
            top_n,
            streaming,
        },
    ) {
        Ok(turns) => turns,
        Err((status, code, message)) => {
            respond_error(stream, status, code, &message)?;
            return Ok(status);
        }
    };

    if streaming {
        let (sequence, receiver) = turns.remove(0);
        write!(
            stream,
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n\
             Connection: close\r\n\r\n"
        )?;
        let mut seen: Vec<u32> = Vec::new();
        let mut shown = String::new();
        let mut schema_state = grammar_state_of(&format);
        let mut first = true;
        let mut disconnected = false;
        let mut stopped = false;
        let mut finished: Option<Generation> = None;
        let mut failure: Option<String> = None;
        for event in receiver {
            let (token, logprob, top) = match event {
                Event::Token {
                    token,
                    logprob,
                    top_logprobs,
                } => (token, logprob, top_logprobs),
                Event::Finished(generation) => {
                    finished = Some(*generation);
                    break;
                }
                Event::Failed(message) => {
                    failure = Some(message);
                    break;
                }
            };
            seen.push(token);
            let Ok(text) = served.tokenizer.decode(&seen) else {
                continue;
            };
            if !text.starts_with(shown.as_str()) {
                continue;
            }
            let stop_at = stops.iter().filter_map(|stop| text.find(stop)).min();
            let cut = match stop_at {
                Some(at) => {
                    stopped = true;
                    at
                }
                None => emit_boundary(&text, shown.len(), &stops, false),
            };
            if cut > shown.len() {
                let delta = &text[shown.len()..cut];
                if !advance_grammar(&mut schema_state, delta) {
                    failure =
                        Some("model output does not match the requested JSON schema".to_owned());
                    break;
                }
                let entry = logprob.map(|logprob| {
                    completion_logprob_json(&served.tokenizer, shown.len(), delta, logprob, &top)
                });
                let frame = completion_chunk(
                    &id,
                    created,
                    &served.model,
                    Some(delta),
                    None,
                    entry.as_deref(),
                );
                if sse(stream, &frame).is_err() {
                    disconnected = true;
                    break;
                }
                if first {
                    first = false;
                    if let Ok(mut metrics) = served.metrics.lock() {
                        metrics.time_to_first_token(started.elapsed().as_secs_f64());
                    }
                }
                shown.push_str(delta);
                if let Ok(mut metrics) = served.metrics.lock() {
                    metrics.tokens_generated(1);
                }
            }
            if stopped {
                break;
            }
        }
        if (disconnected || stopped)
            && let Ok(mut engine) = served.engine.lock()
        {
            let _ = engine.cancel(sequence);
        }
        served.router.unregister(sequence);
        if let Ok(mut engine) = served.engine.lock() {
            let _ = engine.release(sequence);
        }
        if disconnected {
            let _ = stream.flush();
            return Ok(200);
        }
        if let Some(message) = failure {
            let _ = sse(stream, &format!(r#"{{"error":{}}}"#, quote(&message)));
            let _ = sse(stream, "[DONE]");
            let _ = stream.flush();
            return Ok(200);
        }
        if stopped {
            let frame = completion_chunk(&id, created, &served.model, None, Some("stop"), None);
            let _ = sse(stream, &frame);
            if include_usage {
                let usage = usage_chunk(
                    &id,
                    created,
                    &served.model,
                    "text_completion",
                    ids.len(),
                    seen.len(),
                );
                let _ = sse(stream, &usage);
            }
            let _ = sse(stream, "[DONE]");
            let _ = stream.flush();
            return Ok(200);
        }
        let Some(finished) = finished else {
            let _ = stream.flush();
            return Ok(200);
        };
        if let Ok(text) = served.tokenizer.decode(&finished.tokens)
            && text.starts_with(shown.as_str())
            && text.len() > shown.len()
        {
            let tail = &text[shown.len()..];
            if !advance_grammar(&mut schema_state, tail) {
                failure = Some("model output does not match the requested JSON schema".to_owned());
            } else {
                let _ = sse(
                    stream,
                    &completion_chunk(&id, created, &served.model, Some(tail), None, None),
                );
            }
        }
        if schema_state
            .as_ref()
            .is_some_and(|state| !state.is_complete())
        {
            failure = Some("JSON schema output ended before the object was complete".to_owned());
        }
        if let Some(message) = failure.take() {
            let _ = sse(stream, &format!(r#"{{"error":{}}}"#, quote(&message)));
            let _ = sse(stream, "[DONE]");
            let _ = stream.flush();
            return Ok(200);
        }
        let reason = finish_reason(&finished.finish);
        let frame = completion_chunk(&id, created, &served.model, None, Some(reason), None);
        let _ = sse(stream, &frame);
        if include_usage {
            let usage = usage_chunk(
                &id,
                created,
                &served.model,
                "text_completion",
                ids.len(),
                finished.tokens.len(),
            );
            let _ = sse(stream, &usage);
        }
        let _ = sse(stream, "[DONE]");
        let _ = stream.flush();
        return Ok(200);
    }

    let prompt_tokens = ids.len();
    let mut completion_tokens = 0usize;
    let mut index = 0usize;
    let mut choices = String::new();
    while !turns.is_empty() {
        let (sequence, receiver) = turns.remove(0);
        let generation = match wait_turn(served, stream, sequence, &receiver) {
            TurnEnd::Finished(generation) => {
                release_sequence(served, sequence);
                generation
            }
            TurnEnd::Failed(message) => {
                release_sequence(served, sequence);
                for (sequence, _) in turns.drain(..) {
                    release_sequence(served, sequence);
                }
                respond_error(stream, 500, "internal_error", &message)?;
                return Ok(500);
            }
            TurnEnd::Ended => {
                release_sequence(served, sequence);
                for (sequence, _) in turns.drain(..) {
                    release_sequence(served, sequence);
                }
                respond_error(
                    stream,
                    500,
                    "internal_error",
                    "the turn ended without a generation",
                )?;
                return Ok(500);
            }
            // Half-closed peer: this turn is cancelled and released; stop the rest and answer
            // nothing — there is no reader left.
            TurnEnd::Disconnected => {
                for (sequence, _) in turns.drain(..) {
                    cancel_sequence(served, sequence);
                }
                return Ok(200);
            }
        };
        let text = served
            .tokenizer
            .decode(&generation.tokens)
            .unwrap_or_default();
        let (text, stopped) = without_stop(&text, &stops);
        if format.is_json() && !valid_json_output(&format, text) {
            for (sequence, _) in turns.drain(..) {
                release_sequence(served, sequence);
            }
            let message = if format.grammar.is_some() {
                "model output does not match the requested JSON schema"
            } else {
                "model output is not a valid JSON object"
            };
            respond_error(stream, 422, "invalid_json_output", message)?;
            return Ok(422);
        }
        let reason = if stopped {
            "stop"
        } else {
            finish_reason(&generation.finish)
        };
        completion_tokens += generation.tokens.len();
        let choice_logprobs = if wants_logprobs {
            logprobs_json(
                &served.tokenizer,
                &generation.tokens,
                &generation.logprobs,
                &generation.top_logprobs,
                text,
            )
        } else {
            "null".to_owned()
        };
        if !choices.is_empty() {
            choices.push(',');
        }
        choices.push_str(&format!(
            r#"{{"text":{},"index":{},"logprobs":{choice_logprobs},"finish_reason":{}}}"#,
            quote(text),
            index,
            quote(reason)
        ));
        index += 1;
    }
    let body = format!(
        r#"{{"id":{},"object":"text_completion","created":{created},"model":{},"choices":[{choices}],"usage":{{"prompt_tokens":{prompt_tokens},"completion_tokens":{completion_tokens},"total_tokens":{}}}}}"#,
        quote(&id),
        quote(&served.model),
        prompt_tokens + completion_tokens
    );
    respond(stream, 200, "OK", "application/json", &body)?;
    if let Ok(mut metrics) = served.metrics.lock() {
        metrics.tokens_generated(completion_tokens as u64);
    }
    Ok(200)
}

fn messages_of(request: &Json) -> Result<Vec<ChatMessage>, String> {
    let items = request
        .get("messages")
        .and_then(Json::as_array)
        .ok_or_else(|| "messages must be an array".to_owned())?;
    if items.is_empty() {
        return Err("messages must not be empty".to_owned());
    }
    let mut messages = Vec::with_capacity(items.len());
    for item in items {
        let role = item
            .get("role")
            .and_then(Json::as_str)
            .ok_or_else(|| "every message needs a role".to_owned())?;
        let content = match item.get("content") {
            Some(Json::String(text)) => text.clone(),
            Some(Json::Array(parts)) => {
                let mut joined = String::new();
                for part in parts {
                    if let Some(text) = part.get("text").and_then(Json::as_str) {
                        joined.push_str(text);
                    }
                }
                joined
            }
            // OpenAI clients send `content: null` on an assistant turn that only carries calls.
            Some(Json::Null) if role == "assistant" && item.get("tool_calls").is_some() => {
                String::new()
            }
            _ => return Err("every message needs string content".to_owned()),
        };
        messages.push(match role {
            "system" => ChatMessage::system(content),
            "user" => ChatMessage::user(content),
            "assistant" => ChatMessage::assistant(content),
            "tool" => ChatMessage::tool(content),
            other => return Err(format!("unsupported role {other:?}")),
        });
    }
    Ok(messages)
}

/// Whether the request supplies tools, after validating the OpenAI-shaped definitions and
/// `tool_choice`. A choice that names a tool must name a declared one; the parsed choice is a
/// request hint, not a constraint on decoding (grammar-constrained output is a separate task).
fn tools_of(request: &Json) -> Result<bool, String> {
    let Some(value) = request.get("tools") else {
        if request.get("tool_choice").is_some() {
            return Err("tool_choice needs tools".to_owned());
        }
        return Ok(false);
    };
    let Json::Array(items) = value else {
        return Err("tools must be an array".to_owned());
    };
    if items.len() > MAX_TOOLS {
        return Err(format!("tools accepts at most {MAX_TOOLS} entries"));
    }
    let mut names: Vec<&str> = Vec::with_capacity(items.len());
    for item in items {
        let kind = item
            .get("type")
            .and_then(Json::as_str)
            .ok_or_else(|| "each tool needs a type".to_owned())?;
        if kind != "function" {
            return Err(format!("tool type {kind:?} is not supported"));
        }
        let function = item
            .get("function")
            .ok_or_else(|| "each tool needs a function definition".to_owned())?;
        let name = function
            .get("name")
            .and_then(Json::as_str)
            .filter(|name| !name.is_empty() && name.len() <= MAX_TOOL_NAME_LEN)
            .ok_or_else(|| {
                format!("tool function needs a non-empty name of at most {MAX_TOOL_NAME_LEN} bytes")
            })?;
        if let Some(parameters) = function.get("parameters")
            && !matches!(parameters, Json::Object(_))
        {
            return Err("tool parameters must be a JSON schema object".to_owned());
        }
        if names.contains(&name) {
            return Err(format!("tool {name:?} is declared twice"));
        }
        names.push(name);
    }
    if let Some(choice) = request.get("tool_choice") {
        match choice {
            Json::String(name) if matches!(name.as_str(), "auto" | "none" | "required") => {}
            Json::Object(_) => {
                let kind = choice
                    .get("type")
                    .and_then(Json::as_str)
                    .ok_or_else(|| "tool_choice needs a type".to_owned())?;
                if kind != "function" {
                    return Err(format!("tool_choice type {kind:?} is not supported"));
                }
                let name = choice
                    .get("function")
                    .and_then(|function| function.get("name"))
                    .and_then(Json::as_str)
                    .ok_or_else(|| "a named tool_choice needs a function name".to_owned())?;
                if !names.contains(&name) {
                    return Err(format!("tool_choice names undeclared tool {name:?}"));
                }
            }
            _ => {
                return Err(
                    "tool_choice must be auto, none, required, or a function object".to_owned(),
                );
            }
        }
    }
    Ok(!items.is_empty())
}

/// Text outside closed tool-call tags, plus the calls complete enough to emit. An unclosed tag is
/// held back from content instead of being shown token by token or guessed at before it closes.
fn tool_view(
    text: &str,
    enabled: bool,
    call_prefix: &str,
) -> Result<(String, Vec<ToolCall>), String> {
    if !enabled {
        return Ok((text.to_owned(), Vec::new()));
    }
    let mut visible = String::with_capacity(text.len());
    let mut calls = Vec::new();
    let mut rest = text;
    loop {
        let Some(start) = rest.find(TOOL_CALL_OPEN) else {
            visible.push_str(rest);
            return Ok((visible, calls));
        };
        visible.push_str(&rest[..start]);
        let after_open = &rest[start + TOOL_CALL_OPEN.len()..];
        let Some(end) = after_open.find(TOOL_CALL_CLOSE) else {
            return Ok((visible, calls));
        };
        calls.push(parse_tool_call(
            &after_open[..end],
            call_prefix,
            calls.len(),
        )?);
        rest = &after_open[end + TOOL_CALL_CLOSE.len()..];
    }
}

/// Byte offset before a tool-call tag that has started arriving but is not complete yet.
fn hold_tool_tag_prefix(text: &str) -> usize {
    for length in (1..TOOL_CALL_OPEN.len()).rev() {
        if text.len() < length {
            continue;
        }
        let at = text.len() - length;
        if text.is_char_boundary(at) && TOOL_CALL_OPEN.starts_with(&text[at..]) {
            return at;
        }
    }
    text.len()
}

fn parse_tool_call(inner: &str, call_prefix: &str, index: usize) -> Result<ToolCall, String> {
    let value = Json::parse(inner.trim())
        .map_err(|error| format!("tool call is not valid JSON: {error}"))?;
    let name = value
        .get("name")
        .and_then(Json::as_str)
        .filter(|name| !name.is_empty())
        .ok_or_else(|| "a tool call needs a non-empty function name".to_owned())?;
    let arguments = value
        .get("arguments")
        .ok_or_else(|| "a tool call needs arguments".to_owned())?;
    let arguments = match arguments {
        Json::Object(_) => stringify(arguments),
        Json::String(text) => {
            let parsed = Json::parse(text)
                .map_err(|error| format!("tool arguments are not valid JSON: {error}"))?;
            if !matches!(parsed, Json::Object(_)) {
                return Err("tool arguments must be a JSON object".to_owned());
            }
            text.clone()
        }
        _ => return Err("tool arguments must be a JSON object".to_owned()),
    };
    Ok(ToolCall {
        id: format!("call_{call_prefix}_{index}"),
        name: name.to_owned(),
        arguments,
    })
}

fn tool_calls_json(calls: &[ToolCall]) -> String {
    let mut entries = String::new();
    for call in calls {
        if !entries.is_empty() {
            entries.push(',');
        }
        entries.push_str(&format!(
            r#"{{"id":{},"type":"function","function":{{"name":{},"arguments":{}}}}}"#,
            quote(&call.id),
            quote(&call.name),
            quote(&call.arguments)
        ));
    }
    format!("[{entries}]")
}

/// Non-streaming `message`: unchanged for plain text, with `tool_calls` when the model asked for one.
fn assistant_message(content: &str, calls: &[ToolCall]) -> String {
    if calls.is_empty() {
        format!(r#"{{"role":"assistant","content":{}}}"#, quote(content))
    } else {
        format!(
            r#"{{"role":"assistant","content":null,"tool_calls":{}}}"#,
            tool_calls_json(calls)
        )
    }
}

/// The SSE chunk carrying one or more newly complete tool calls, in OpenAI's incremental shape.
fn tool_delta_chunk(
    id: &str,
    created: u64,
    model: &str,
    start: usize,
    calls: &[ToolCall],
) -> String {
    let mut entries = String::new();
    for (offset, call) in calls.iter().enumerate() {
        if offset > 0 {
            entries.push(',');
        }
        entries.push_str(&format!(
            r#"{{"index":{},"id":{},"type":"function","function":{{"name":{},"arguments":{}}}}}"#,
            start + offset,
            quote(&call.id),
            quote(&call.name),
            quote(&call.arguments)
        ));
    }
    format!(
        r#"{{"id":{},"object":"chat.completion.chunk","created":{created},"model":{},"choices":[{{"index":0,"delta":{{"tool_calls":[{entries}]}},"logprobs":null,"finish_reason":null}}]}}"#,
        quote(id),
        quote(model)
    )
}

/// The requested response shape. `json_object` keeps the old loose validation; `json_schema`
/// carries the grammar compiled from the client's schema, one parsed grammar shared by every
/// choice of the request.
#[derive(Debug, Clone)]
struct ResponseFormat {
    json_object: bool,
    grammar: Option<Grammar>,
}

impl ResponseFormat {
    const fn text() -> Self {
        Self {
            json_object: false,
            grammar: None,
        }
    }

    const fn json_object() -> Self {
        Self {
            json_object: true,
            grammar: None,
        }
    }

    const fn is_json(&self) -> bool {
        self.json_object || self.grammar.is_some()
    }
}

/// Validate `response_format` and compile a schema, if one was supplied. `strict` changes nothing
/// here: the generated grammar admits only declared properties, which is the stricter reading in
/// both cases.
fn response_format_of(request: &Json) -> Result<ResponseFormat, String> {
    let Some(format) = request.get("response_format") else {
        return Ok(ResponseFormat::text());
    };
    let kind = format.get("type").and_then(Json::as_str).unwrap_or("text");
    match kind {
        "text" => Ok(ResponseFormat::text()),
        "json_object" => Ok(ResponseFormat::json_object()),
        "json_schema" => {
            let spec = format.get("json_schema").ok_or_else(|| {
                "response_format json_schema needs a json_schema object".to_owned()
            })?;
            if let Some(name) = spec.get("name").and_then(Json::as_str)
                && name.is_empty()
            {
                return Err("response_format json_schema name must not be empty".to_owned());
            }
            if let Some(strict) = spec.get("strict")
                && !matches!(strict, Json::Bool(_))
            {
                return Err("response_format strict must be a boolean".to_owned());
            }
            let schema = spec
                .get("schema")
                .ok_or_else(|| "response_format json_schema needs a schema".to_owned())?;
            let grammar = grammar_of_schema(schema)?;
            Ok(ResponseFormat {
                json_object: false,
                grammar: Some(grammar),
            })
        }
        other => Err(format!("response_format type {other:?} is not supported")),
    }
}

/// The grammar cursor of one streaming choice, advanced only by text that was actually emitted.
///
/// The engine still draws tokens itself (`Engine::sample` calls `Sampler::sample*`), and
/// `Engine::set_sampler` only holds a `SamplerConfig`: there is no per-request grammar hook a
/// handler can set. Until that hook exists, a rejected delta stops the stream instead of being
/// masked out of the draw — see the wiring note in the task report.
fn grammar_state_of(format: &ResponseFormat) -> Option<GrammarState> {
    format.grammar.as_ref().map(Grammar::start)
}

/// Accept the next delta only if it continues the schema. The cursor belongs to this one turn;
/// a rejected delta must never reach the client, so the caller turns it into an SSE error.
fn advance_grammar(state: &mut Option<GrammarState>, delta: &str) -> bool {
    let Some(current) = state.take() else {
        return true;
    };
    match current.consume(delta.as_bytes()) {
        Some(next) => {
            *state = Some(next);
            true
        }
        None => false,
    }
}

/// Non-streaming check: the whole reply must be valid JSON and, for a schema, match the compiled
/// grammar exactly. `json_object` keeps its stricter object-only shape.
fn valid_json_output(format: &ResponseFormat, text: &str) -> bool {
    match &format.grammar {
        Some(grammar) => {
            Json::parse(text).is_ok()
                && grammar
                    .start()
                    .consume(text.as_bytes())
                    .is_some_and(|state| state.is_complete())
        }
        None => is_json_object(text),
    }
}

/// A JSON-mode reply must be one complete object, not just any JSON value.
fn is_json_object(text: &str) -> bool {
    matches!(Json::parse(text), Ok(Json::Object(_)))
}

/// Shared GBNF rules for JSON text. Every schema node becomes one short rule reference, so the
/// sampler's derive depth limit is not approached by a schema of a reasonable size.
const JSON_GRAMMAR_RULES: &str = r#"
ws ::= [ \t\n\r]*
json_string ::= ws "\"" json_char* "\"" ws
json_char ::= [^"\\\x00-\x1f] | "\\" json_escape
json_escape ::= "\"" | "\\" | "/" | "b" | "f" | "n" | "r" | "t" | "u" hex hex hex hex
hex ::= [0-9a-fA-F]
json_number ::= ws "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] ("+" | "-")? [0-9]+)? ws
json_any ::= ws (json_string | json_number | "true" | "false" | "null" | json_object | json_array) ws
json_member ::= ws json_string ws ":" ws json_any ws
json_object ::= ws "{" ws (json_member ("," ws json_member)*)? ws "}" ws
json_array ::= ws "[" ws (json_any ("," ws json_any)*)? ws "]" ws
"#;

/// Keep a hostile request from expanding into a grammar with thousands of rules.
const MAX_SCHEMA_PROPERTIES: usize = 64;
const MAX_SCHEMA_ENUM: usize = 64;

/// A GBNF literal: the bytes between the quotes, with GBNF's own escapes applied.
fn gbnf_literal(text: &str) -> String {
    let mut bytes = Vec::with_capacity(text.len() + 2);
    bytes.push(b'"');
    for &byte in text.as_bytes() {
        match byte {
            b'"' => bytes.extend_from_slice(b"\\\""),
            b'\\' => bytes.extend_from_slice(b"\\\\"),
            b'\n' => bytes.extend_from_slice(b"\\n"),
            b'\r' => bytes.extend_from_slice(b"\\r"),
            b'\t' => bytes.extend_from_slice(b"\\t"),
            0x00..=0x1f | 0x7f => bytes.extend_from_slice(format!("\\x{byte:02x}").as_bytes()),
            other => bytes.push(other),
        }
    }
    bytes.push(b'"');
    String::from_utf8(bytes).expect("a UTF-8 string with ASCII escapes stays UTF-8")
}

/// A JSON string literal written as GBNF source: the emitted bytes are the JSON escapes, not the
/// decoded characters, so a key or enum value containing a quote stays valid JSON.
fn json_string_gbnf_literal(text: &str) -> String {
    let mut json = vec![b'"'];
    for &byte in text.as_bytes() {
        match byte {
            b'"' => json.extend_from_slice(b"\\\""),
            b'\\' => json.extend_from_slice(b"\\\\"),
            b'\n' => json.extend_from_slice(b"\\n"),
            b'\r' => json.extend_from_slice(b"\\r"),
            b'\t' => json.extend_from_slice(b"\\t"),
            0x08 => json.extend_from_slice(b"\\b"),
            0x0c => json.extend_from_slice(b"\\f"),
            0x00..=0x1f => json.extend_from_slice(format!("\\u{byte:04x}").as_bytes()),
            other => json.push(other),
        }
    }
    json.push(b'"');
    let json = String::from_utf8(json).expect("JSON escapes are ASCII and the source was UTF-8");
    gbnf_literal(&json)
}

/// A schema is accepted only for the constructs the grammar can express exactly. Unsupported
/// constraints are an error, never silently ignored: ignoring one would promise a shape we do not
/// enforce.
fn grammar_of_schema(schema: &Json) -> Result<Grammar, String> {
    if !matches!(schema, Json::Object(_)) {
        return Err("response_format schema must be an object".to_owned());
    }
    let mut builder = SchemaGrammar {
        rules: Vec::new(),
        next: 0,
    };
    let root = builder.value(schema)?;
    let mut source = format!("root ::= ws {root} ws\n");
    source.push_str(JSON_GRAMMAR_RULES);
    for rule in &builder.rules {
        source.push_str(rule);
    }
    Grammar::parse(&source).map_err(|error| {
        format!("response_format schema cannot be expressed as a grammar: {error}")
    })
}

/// Collects the rule definitions of one schema. Generated names cannot collide with the shared
/// `json_*` rules or with each other.
struct SchemaGrammar {
    rules: Vec<String>,
    next: usize,
}

impl SchemaGrammar {
    fn name(&mut self) -> String {
        self.next += 1;
        format!("v{}", self.next)
    }

    /// Emit one rule for this schema node and return its name, so a nested schema is referenced
    /// rather than inlined at every use.
    fn value(&mut self, schema: &Json) -> Result<String, String> {
        let name = self.name();
        let expression = self.expression(schema)?;
        self.rules.push(format!("{name} ::= {expression}\n"));
        Ok(name)
    }

    fn expression(&mut self, schema: &Json) -> Result<String, String> {
        if let Some(Json::Array(values)) = schema.get("enum") {
            if values.is_empty() || values.len() > MAX_SCHEMA_ENUM {
                return Err(format!("schema enum needs 1 to {MAX_SCHEMA_ENUM} values"));
            }
            let mut branches = Vec::with_capacity(values.len());
            for value in values {
                branches.push(match value {
                    Json::String(text) => json_string_gbnf_literal(text),
                    Json::Number(_) | Json::Bool(_) | Json::Null => gbnf_literal(&stringify(value)),
                    _ => {
                        return Err(
                            "schema enum values must be strings, numbers, booleans or null"
                                .to_owned(),
                        );
                    }
                });
            }
            return Ok(branches.join(" | "));
        }
        let types: Vec<&str> = match schema.get("type") {
            Some(Json::String(kind)) => vec![kind.as_str()],
            Some(Json::Array(kinds)) => kinds
                .iter()
                .map(Json::as_str)
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| "schema type array must contain strings".to_owned())?,
            None if schema.get("properties").is_some() => vec!["object"],
            None if schema.get("items").is_some() => vec!["array"],
            None => return Err("response_format schema needs a type".to_owned()),
            Some(_) => {
                return Err(
                    "response_format type must be a string or an array of strings".to_owned(),
                );
            }
        };
        if types.is_empty() {
            return Err("schema type array must not be empty".to_owned());
        }
        let mut branches = Vec::with_capacity(types.len());
        for kind in types {
            branches.push(match kind {
                "object" => self.object_expression(schema)?,
                "array" => self.array_expression(schema)?,
                "string" => "json_string".to_owned(),
                "number" | "integer" => "json_number".to_owned(),
                "boolean" => r#"("true" | "false")"#.to_owned(),
                "null" => r#""null""#.to_owned(),
                other => return Err(format!("unsupported schema type {other:?}")),
            });
        }
        Ok(if branches.len() == 1 {
            branches.remove(0)
        } else {
            format!("({})", branches.join(" | "))
        })
    }

    fn object_expression(&mut self, schema: &Json) -> Result<String, String> {
        let properties: Vec<&(String, Json)> = match schema.get("properties") {
            Some(Json::Object(items)) => items.iter().collect(),
            None => Vec::new(),
            Some(_) => return Err("schema properties must be an object".to_owned()),
        };
        if properties.len() > MAX_SCHEMA_PROPERTIES {
            return Err(format!(
                "schema object accepts at most {MAX_SCHEMA_PROPERTIES} properties"
            ));
        }
        let required: Vec<&str> = match schema.get("required") {
            Some(Json::Array(items)) => items
                .iter()
                .map(Json::as_str)
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| "schema required must contain strings".to_owned())?,
            None => Vec::new(),
            Some(_) => return Err("schema required must be an array".to_owned()),
        };
        let mut ordered: Vec<(&(String, Json), bool)> = Vec::with_capacity(properties.len());
        for property in &properties {
            if ordered.iter().any(|(other, _)| other.0 == property.0) {
                return Err("schema object has duplicate properties".to_owned());
            }
            ordered.push((property, required.contains(&property.0.as_str())));
        }
        for name in &required {
            if !properties.iter().any(|property| property.0 == *name) {
                return Err(format!("required property {name:?} has no schema"));
            }
        }
        // Required pairs come first, so an optional pair is never followed by a mandatory one:
        // skipping an optional pair cannot leave a comma without its value.
        ordered.sort_by_key(|(_, is_required)| !*is_required);

        let mut fields = Vec::with_capacity(ordered.len());
        for (index, (property, _)) in ordered.iter().enumerate() {
            let value = self.value(&property.1)?;
            fields.push(format!(
                "f{index} ::= {} ws \":\" ws {value} ws\n",
                json_string_gbnf_literal(&property.0)
            ));
        }
        // `o{i}` is the rest of the object from field `i`. `nullable[i]` is true when every
        // remaining field is optional, so that rest may be empty. A required field whose suffix
        // still holds a required field must emit its comma: making it optional lets `{"a":1}`
        // satisfy a schema that requires both `a` and `b`.
        let mut nullable = vec![true; ordered.len() + 1];
        for index in (0..ordered.len()).rev() {
            nullable[index] = !ordered[index].1 && nullable[index + 1];
        }
        // A skipped optional field must not emit its comma, so the comma lives inside the branch
        // that emits the field.
        let mut continuations = vec![format!("o{} ::= \"\"\n", ordered.len())];
        for index in (0..ordered.len()).rev() {
            let next = index + 1;
            let branch = if nullable[next] {
                format!("f{index} (\",\" ws o{next})?")
            } else {
                format!("f{index} \",\" ws o{next}")
            };
            let expression = if ordered[index].1 {
                branch
            } else {
                format!("{branch} | o{next}")
            };
            continuations.push(format!("o{index} ::= {expression}\n"));
        }
        self.rules.extend(fields);
        self.rules.extend(continuations);
        Ok("ws \"{\" ws o0 \"}\" ws".to_owned())
    }

    fn array_expression(&mut self, schema: &Json) -> Result<String, String> {
        let item = match schema.get("items") {
            Some(items) => self.value(items)?,
            None => "json_any".to_owned(),
        };
        Ok(format!(
            "ws \"[\" ws ({item} (\",\" ws {item})*)? ws \"]\" ws"
        ))
    }
}

fn sampler_of(request: &Json) -> Result<SamplerConfig, String> {
    let mut sampler = SamplerConfig::default();
    if let Some(value) = request.get("temperature").and_then(Json::as_f64) {
        sampler.temperature = value.clamp(0.0, 2.0) as f32;
    }
    if let Some(value) = request.get("top_p").and_then(Json::as_f64)
        && value > 0.0
    {
        sampler.top_p = (value.clamp(f32::MIN_POSITIVE as f64, 1.0)) as f32;
    }
    if let Some(value) = request.get("top_k").and_then(Json::as_u32) {
        sampler.top_k = value as usize;
    }
    if let Some(value) = request.get("min_p").and_then(Json::as_f64) {
        sampler.min_p = (value.clamp(0.0, 0.999_999)) as f32;
    }
    if let Some(value) = request.get("seed").and_then(Json::as_u32) {
        sampler.seed = u64::from(value);
    }
    if let Some(value) = request.get("repetition_penalty").and_then(Json::as_f64)
        && value > 0.0
        && value.is_finite()
    {
        sampler.repetition_penalty = value as f32;
    }
    for (key, target) in [
        ("presence_penalty", &mut sampler.presence_penalty),
        ("frequency_penalty", &mut sampler.frequency_penalty),
    ] {
        if let Some(value) = request.get(key).and_then(Json::as_f64)
            && value.is_finite()
        {
            *target = value.clamp(-2.0, 2.0) as f32;
        }
    }
    if let Some(value) = request.get("logit_bias") {
        let Json::Object(entries) = value else {
            return Err("logit_bias must be an object mapping token ids to numbers".to_owned());
        };
        if entries.len() > MAX_LOGIT_BIAS {
            return Err(format!(
                "logit_bias accepts at most {MAX_LOGIT_BIAS} entries"
            ));
        }
        for (slot, (key, value)) in entries.iter().enumerate() {
            let id = key
                .parse::<u32>()
                .map_err(|_| format!("logit_bias key {key:?} is not a token id"))?;
            let bias = value
                .as_f64()
                .ok_or_else(|| format!("logit_bias for {key:?} must be a number"))?;
            if !bias.is_finite() {
                return Err(format!("logit_bias for {key:?} must be finite"));
            }
            sampler.logit_bias[slot] = Some((id, bias.clamp(-100.0, 100.0) as f32));
        }
    }
    Ok(sampler)
}

/// Stop sequences from a request: one string or an array of up to four, as OpenAI defines them.
fn stop_sequences_of(request: &Json) -> Result<Vec<String>, String> {
    let Some(value) = request.get("stop") else {
        return Ok(Vec::new());
    };
    let mut stops = Vec::new();
    match value {
        Json::String(text) => {
            if !text.is_empty() {
                stops.push(text.clone());
            }
        }
        Json::Array(items) => {
            if items.len() > MAX_STOP_SEQUENCES {
                return Err(format!("stop accepts at most {MAX_STOP_SEQUENCES} strings"));
            }
            for item in items {
                match item {
                    Json::String(text) if !text.is_empty() => stops.push(text.clone()),
                    _ => return Err("stop must be a string or an array of strings".to_owned()),
                }
            }
        }
        _ => return Err("stop must be a string or an array of strings".to_owned()),
    }
    Ok(stops)
}

/// Generated text up to the earliest stop sequence, and whether one was found.
fn without_stop<'a>(text: &'a str, stops: &[String]) -> (&'a str, bool) {
    match stops.iter().filter_map(|stop| text.find(stop)).min() {
        Some(at) => (&text[..at], true),
        None => (text, false),
    }
}

/// How much of `text` may be emitted without cutting a stop sequence in half.
///
/// Until the turn finishes, the last `longest stop - 1` bytes are held back: a stop sequence can
/// arrive across token boundaries, so text that looks safe now may become its prefix next token.
fn emit_boundary(text: &str, shown: usize, stops: &[String], finished: bool) -> usize {
    if finished {
        return text.len();
    }
    let hold = stops
        .iter()
        .map(String::len)
        .max()
        .unwrap_or(0)
        .saturating_sub(1);
    let mut cut = text.len().saturating_sub(hold).max(shown);
    while cut > shown && !text.is_char_boundary(cut) {
        cut -= 1;
    }
    cut
}

/// Attach a turn to the engine and return the receiver its tokens arrive on.
/// A queued turn: its sequence id and the channel its tokens arrive on.
type QueuedTurn = (u64, mpsc::Receiver<Event>);

/// Release one turn's blocks and drop its route.
fn release_sequence(served: &Served, sequence: u64) {
    served.router.unregister(sequence);
    if let Ok(mut engine) = served.engine.lock() {
        let _ = engine.release(sequence);
    }
}

/// Cancel one turn, drop its route, and release its blocks. Cancelling is idempotent, so a turn
/// the scheduler already stopped is harmless.
fn cancel_sequence(served: &Served, sequence: u64) {
    served.router.unregister(sequence);
    if let Ok(mut engine) = served.engine.lock() {
        let _ = engine.cancel(sequence);
        let _ = engine.release(sequence);
    }
}

/// What a non-streaming turn ended with.
enum TurnEnd {
    Finished(Generation),
    Failed(String),
    /// The route was dropped with no terminal event.
    Ended,
    /// The client half-closed its request side: the turn was cancelled, nothing to answer.
    Disconnected,
}

/// How long a non-streaming handler waits between checks for a half-closed peer.
const HALF_CLOSE_POLL: Duration = Duration::from_millis(25);

/// Wait for a non-streaming turn's terminal event. Tokens are ignored (`Event::Finished` carries
/// the full `Generation`), and while waiting the peer is polled for half-close: a non-streaming
/// caller reads nothing back until the whole turn is done, so a disconnect would otherwise go
/// unnoticed and the turn would run to completion for no one. Half-close cancels the turn.
fn wait_turn(
    served: &Served,
    stream: &mut dyn Transport,
    sequence: u64,
    receiver: &mpsc::Receiver<Event>,
) -> TurnEnd {
    loop {
        match receiver.recv_timeout(HALF_CLOSE_POLL) {
            Ok(Event::Token { .. }) => {}
            Ok(Event::Finished(generation)) => return TurnEnd::Finished(*generation),
            Ok(Event::Failed(message)) => return TurnEnd::Failed(message),
            Err(RecvTimeoutError::Disconnected) => return TurnEnd::Ended,
            Err(RecvTimeoutError::Timeout) => {}
        }
        // A non-streaming request reads nothing after its body, so nothing else would notice.
        if stream.half_closed() {
            cancel_sequence(served, sequence);
            return TurnEnd::Disconnected;
        }
    }
}

/// Per-request turn switches shared by every choice (`n`) of one request.
#[derive(Clone, Copy)]
struct TurnFlags {
    logprobs: bool,
    top_n: usize,
    /// SSE streaming route: fed every token; non-streaming needs only the terminal event.
    streaming: bool,
}

/// Attach `n` turns for one request, releasing the ones already queued if a later admit fails.
fn attach_turns(
    served: &Served,
    ids: &[u32],
    max_tokens: u32,
    sampler: SamplerConfig,
    n: usize,
    flags: TurnFlags,
) -> Result<Vec<QueuedTurn>, (u16, &'static str, String)> {
    let mut turns = Vec::with_capacity(n);
    for choice in 0..n {
        match attach_turn(
            served,
            ids,
            max_tokens,
            seed_for_choice(sampler, choice),
            flags,
        ) {
            Ok(turn) => turns.push(turn),
            Err(error) => {
                for (sequence, _) in turns.drain(..) {
                    release_sequence(served, sequence);
                }
                return Err(error);
            }
        }
    }
    Ok(turns)
}

/// Give each of the `n` choices its own seed.
///
/// Every turn restarts its sampler from the same configuration, so sharing the seed would make
/// every choice draw the same tokens. The first choice keeps the requested seed, which keeps a
/// single-choice request reproducible.
fn seed_for_choice(mut sampler: SamplerConfig, choice: usize) -> SamplerConfig {
    sampler.seed = sampler.seed.wrapping_add(choice as u64);
    sampler
}

fn attach_turn(
    served: &Served,
    ids: &[u32],
    max_tokens: u32,
    sampler: SamplerConfig,
    flags: TurnFlags,
) -> Result<QueuedTurn, (u16, &'static str, String)> {
    // Bounded queue: a handler that stops draining backs up here and the scheduler cancels the
    // turn (`Router::dispatch`, `try_send`) instead of queueing tokens without limit.
    let (sender, receiver) = mpsc::sync_channel(EVENT_QUEUE_CAPACITY);
    let _admitting = served.router.admitting();
    let sequence = {
        // The lock is held only long enough to attach this request's sampler and queue its turn. The
        // scheduler does the work, so other requests can join the same forward pass instead of
        // queueing behind this one.
        let mut engine = served
            .engine
            .lock()
            .map_err(|_| (500, "internal_error", "engine lock was poisoned".to_owned()))?;
        engine.set_sampler(sampler);
        let sequence = engine.admit(ids, max_tokens).map_err(|error| {
            let (status, code) = map_engine_error(&error);
            (status, code, error.to_string())
        })?;
        engine
            .set_logprobs(sequence, flags.logprobs)
            .map_err(|error| {
                let (status, code) = map_engine_error(&error);
                (status, code, error.to_string())
            })?;
        engine
            .set_top_logprobs(sequence, flags.top_n)
            .map_err(|error| {
                let (status, code) = map_engine_error(&error);
                (status, code, error.to_string())
            })?;
        // The route goes in before the turn is queued: a step that starts the moment after
        // `enqueue` must already have somewhere to send the first token.
        served.router.register(sequence, sender, flags.streaming);
        if let Err(error) = engine.enqueue(sequence) {
            served.router.unregister(sequence);
            let _ = engine.release(sequence);
            let (status, code) = map_engine_error(&error);
            return Err((status, code, error.to_string()));
        }
        sequence
    };
    served.router.wake();
    Ok((sequence, receiver))
}

/// Keeps the router's admit count honest on every path out of [`attach_turn`].
fn include_usage_of(request: &Json) -> bool {
    request
        .get("stream_options")
        .and_then(|options| options.get("include_usage"))
        .and_then(Json::as_bool)
        .unwrap_or(false)
}

/// `n` from the request, clamped to what one batch can hold.
fn choices_of(request: &Json) -> Result<usize, String> {
    let n = request.get("n").and_then(Json::as_u32).unwrap_or(1);
    if n == 0 {
        return Err("n must be at least 1".to_owned());
    }
    if n as usize > MAX_CHOICES {
        return Err(format!("n is at most {MAX_CHOICES} on this server"));
    }
    Ok(n as usize)
}

fn finish_reason(finish: &vipera_runtime::FinishReason) -> &'static str {
    match finish {
        vipera_runtime::FinishReason::EndOfSequence => "stop",
        vipera_runtime::FinishReason::Length => "length",
        vipera_runtime::FinishReason::Cancelled => "cancelled",
        vipera_runtime::FinishReason::Error => "error",
    }
}

pub(crate) fn map_engine_error(error: &ViperaError) -> (u16, &'static str) {
    match error.exit_code() {
        2 => (400, "invalid_request"),
        3 => (422, "context_too_long"),
        _ => (500, "internal_error"),
    }
}

fn chunk(
    id: &str,
    created: u64,
    model: &str,
    content: Option<&str>,
    finish: Option<&str>,
    logprob: Option<&str>,
) -> String {
    let delta = match content {
        Some(text) => format!(r#"{{"role":"assistant","content":{}}}"#, quote(text)),
        None => "{}".to_owned(),
    };
    let reason = match finish {
        Some(reason) => quote(reason),
        None => "null".to_owned(),
    };
    let logprobs = match logprob {
        Some(entry) => format!(r#"{{"content":[{entry}]}}"#),
        None => "null".to_owned(),
    };
    format!(
        r#"{{"id":{},"object":"chat.completion.chunk","created":{created},"model":{},"choices":[{{"index":0,"delta":{delta},"logprobs":{logprobs},"finish_reason":{reason}}}]}}"#,
        quote(id),
        quote(model)
    )
}

/// One streaming token's logprob entry, shaped like an entry of the non-streaming array.
/// Non-finite values become `null`, as in `logprobs_json`: `NaN`/`inf` is not valid JSON.
fn stream_logprob_json(
    tokenizer: &Tokenizer,
    delta: &str,
    logprob: f32,
    top: &[(u32, f32)],
) -> String {
    let logprob = if logprob.is_finite() {
        format!("{logprob}")
    } else {
        "null".to_owned()
    };
    let mut alternatives = String::new();
    for (id, probability) in top {
        let Ok(token_text) = tokenizer.decode(&[*id]) else {
            continue;
        };
        let probability = if probability.is_finite() {
            format!("{probability}")
        } else {
            "null".to_owned()
        };
        if !alternatives.is_empty() {
            alternatives.push(',');
        }
        alternatives.push_str(&format!(
            r#"{{"token":{},"logprob":{probability},"bytes":null}}"#,
            quote(&token_text)
        ));
    }
    format!(
        r#"{{"token":{},"logprob":{logprob},"bytes":null,"top_logprobs":[{alternatives}]}}"#,
        quote(delta)
    )
}

/// OpenAI's `logprobs.content`: one entry per generated token, decoding each token as the delta
/// from the text shown so far. Entries stop before any text past `visible`, so a stop sequence is
/// not reported as a generated token.
fn logprobs_json(
    tokenizer: &Tokenizer,
    tokens: &[u32],
    logprobs: &[f32],
    top: &[Vec<(u32, f32)>],
    visible: &str,
) -> String {
    let mut entries = String::new();
    let mut shown = String::new();
    for (index, _) in tokens.iter().enumerate() {
        let Ok(text) = tokenizer.decode(&tokens[..=index]) else {
            continue;
        };
        if text.len() > visible.len() || !text.starts_with(shown.as_str()) {
            break;
        }
        let delta = &text[shown.len()..];
        let logprob = logprobs.get(index).copied().unwrap_or(f32::NAN);
        let logprob = if logprob.is_finite() {
            format!("{logprob}")
        } else {
            "null".to_owned()
        };
        let mut alternatives = String::new();
        for (id, probability) in top.get(index).map(Vec::as_slice).unwrap_or(&[]) {
            let Ok(token_text) = tokenizer.decode(&[*id]) else {
                continue;
            };
            let probability = if probability.is_finite() {
                format!("{probability}")
            } else {
                "null".to_owned()
            };
            if !alternatives.is_empty() {
                alternatives.push(',');
            }
            alternatives.push_str(&format!(
                r#"{{"token":{},"logprob":{probability},"bytes":null}}"#,
                quote(&token_text)
            ));
        }
        if !entries.is_empty() {
            entries.push(',');
        }
        entries.push_str(&format!(
            r#"{{"token":{},"logprob":{logprob},"bytes":null,"top_logprobs":[{alternatives}]}}"#,
            quote(delta)
        ));
        shown = text;
    }
    format!(r#"{{"content":[{entries}]}}"#)
}

/// The extra chunk OpenAI clients expect when `stream_options.include_usage` is set: no choices,
/// just the token counts for the whole stream.
fn usage_chunk(
    id: &str,
    created: u64,
    model: &str,
    object: &str,
    prompt_tokens: usize,
    completion_tokens: usize,
) -> String {
    format!(
        r#"{{"id":{},"object":{},"created":{created},"model":{},"choices":[],"usage":{{"prompt_tokens":{prompt_tokens},"completion_tokens":{completion_tokens},"total_tokens":{}}}}}"#,
        quote(id),
        quote(object),
        quote(model),
        prompt_tokens + completion_tokens
    )
}

fn completion_chunk(
    id: &str,
    created: u64,
    model: &str,
    content: Option<&str>,
    finish: Option<&str>,
    logprobs: Option<&str>,
) -> String {
    let text = match content {
        Some(text) => quote(text),
        None => quote(""),
    };
    let reason = match finish {
        Some(reason) => quote(reason),
        None => "null".to_owned(),
    };
    let logprobs = logprobs.unwrap_or("null");
    format!(
        r#"{{"id":{},"object":"text_completion","created":{created},"model":{},"choices":[{{"text":{text},"index":0,"logprobs":{logprobs},"finish_reason":{reason}}}]}}"#,
        quote(id),
        quote(model)
    )
}

/// Legacy parallel-array logprobs for `POST /v1/completions`.
///
/// Non-finite logits must never reach this formatter: `NaN`/`inf` is invalid JSON. Tokens that
/// cannot be decoded are skipped rather than emitting a broken string.
fn completion_logprob_json(
    tokenizer: &Tokenizer,
    offset: usize,
    delta: &str,
    logprob: f32,
    top: &[(u32, f32)],
) -> String {
    let logprob = if logprob.is_finite() { logprob } else { 0.0 };
    let mut alternatives = String::new();
    for (id, probability) in top {
        let probability = if probability.is_finite() {
            *probability
        } else {
            continue;
        };
        let Ok(token_text) = tokenizer.decode(&[*id]) else {
            continue;
        };
        if !alternatives.is_empty() {
            alternatives.push(',');
        }
        alternatives.push_str(&format!("{}:{probability}", quote(&token_text)));
    }
    format!(
        r#"{{"tokens":[{}],"token_logprobs":[{logprob}],"top_logprobs":[{{{alternatives}}}],"text_offset":[{offset}]}}"#,
        quote(delta)
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use vipera_core::gguf::GgufFile;
    use vipera_sampler::Sampler;

    #[test]
    fn a_completion_chunk_can_carry_legacy_logprobs() {
        let frame = completion_chunk(
            "cmpl-1",
            42,
            "qwen2",
            Some("hi"),
            None,
            Some(
                r#"{"tokens":["hi"],"token_logprobs":[-0.5],"top_logprobs":[{"hi":-0.5}],"text_offset":[0]}"#,
            ),
        );
        assert!(frame.contains("text_offset"));
        assert!(!frame.contains(r#""logprobs":null"#));
        assert!(frame.contains("text_completion"));
    }

    #[test]
    fn a_conversation_the_template_cannot_render_is_the_callers_error() {
        // The same mapping the chat handler applies to `encode_chat`, so a system-only request is
        // a 400 instead of a 500 that monitoring counts as the server's fault.
        for error in [
            ViperaError::invalid_argument("a chat request needs a user message"),
            ViperaError::unsupported("chat template is not one this build renders"),
        ] {
            assert_eq!(map_engine_error(&error), (400, "invalid_request"));
        }
    }

    #[test]
    fn tool_results_are_accepted_and_unknown_roles_still_rejected() {
        let tool = Json::parse(r#"{"messages":[{"role":"tool","content":"x"}]}"#).unwrap();
        let messages = messages_of(&tool).expect("tool is a defined role");
        assert_eq!(messages[0].role, vipera_tokenizer::Role::Tool);
        assert_eq!(messages[0].content, "x");
        let unknown = Json::parse(r#"{"messages":[{"role":"function","content":"x"}]}"#).unwrap();
        let error = messages_of(&unknown).expect_err("function is not a role");
        assert!(error.contains("unsupported role"), "{error}");
    }

    #[test]
    fn accepts_content_parts_as_well_as_strings() {
        let request = Json::parse(
            r#"{"messages":[{"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]}]}"#,
        )
        .unwrap();
        let messages = messages_of(&request).expect("valid");
        assert_eq!(messages.len(), 1);
    }

    #[test]
    fn sampler_fields_are_clamped() {
        let request = Json::parse(
            r#"{"temperature":9,"top_p":2,"top_k":5,"min_p":-1,"seed":7,"repetition_penalty":1.2,"presence_penalty":5,"frequency_penalty":-5,"logit_bias":{"42":200,"7":-5}}"#,
        )
        .unwrap();
        let sampler = sampler_of(&request).expect("valid request");
        assert_eq!(sampler.logit_bias[0], Some((42, 100.0)));
        assert_eq!(sampler.logit_bias[1], Some((7, -5.0)));
        assert_eq!(sampler.logit_bias[2], None);
        assert_eq!(sampler.presence_penalty, 2.0);
        assert_eq!(sampler.frequency_penalty, -2.0);
        assert_eq!(sampler.temperature, 2.0);
        assert_eq!(sampler.top_p, 1.0);
        assert_eq!(sampler.top_k, 5);
        assert_eq!(sampler.min_p, 0.0);
        assert_eq!(sampler.seed, 7);
        assert!((sampler.repetition_penalty - 1.2).abs() < 1e-6);
    }

    #[test]
    fn response_format_understands_text_object_and_schema() {
        let object = Json::parse(r#"{"response_format":{"type":"json_object"}}"#).unwrap();
        let object = response_format_of(&object).unwrap();
        assert!(object.json_object);
        assert!(object.grammar.is_none());
        let text = Json::parse(r#"{"response_format":{"type":"text"}}"#).unwrap();
        assert!(!response_format_of(&text).unwrap().is_json());
        assert!(
            !response_format_of(&Json::parse("{}").unwrap())
                .unwrap()
                .is_json()
        );
        assert!(
            response_format_of(
                &Json::parse(r#"{"response_format":{"type":"json_schema"}}"#).unwrap()
            )
            .is_err()
        );

        let schema = Json::parse(WEATHER_REQUEST).unwrap();
        let format = response_format_of(&schema).unwrap();
        let grammar = format.grammar.as_ref().expect("a compiled schema grammar");
        assert!(
            grammar
                .start()
                .accepts(br#"{"city":"Hanoi","temperature":22}"#)
        );
        assert!(!grammar.start().accepts(br#"{"city":"Hanoi"}"#));
        assert!(!grammar.start().accepts(b"Hi"));
    }

    /// The fixture schema is the one the tests below compile and sample against.
    const WEATHER_REQUEST: &str = r#"{
        "response_format":{
            "type":"json_schema",
            "json_schema":{"name":"weather","strict":true,"schema":{
                "type":"object",
                "properties":{
                    "city":{"type":"string"},
                    "temperature":{"type":"number"}
                },
                "required":["city","temperature"]
            }}
        }
    }"#;

    #[test]
    fn a_fixture_schema_drives_grammar_constrained_sampling() {
        let request = Json::parse(WEATHER_REQUEST).unwrap();
        let format = response_format_of(&request).unwrap();
        let grammar = format.grammar.as_ref().expect("a compiled schema grammar");
        let mut state = grammar.start();
        // A byte vocabulary keeps the assertion about the chosen token unambiguous: each draw is
        // one byte of the target object, and the mask is applied before top-k truncation.
        let vocab: Vec<Vec<u8>> = (0..=255u8).map(|byte| vec![byte]).collect();
        let mut sampler = Sampler::new(SamplerConfig {
            temperature: 0.0,
            top_k: 1,
            ..SamplerConfig::default()
        })
        .expect("a valid greedy sampler");
        let target = br#"{"city":"Hanoi","temperature":22}"#;
        for &byte in target {
            let allowed = state.allowed_bytes();
            assert!(
                allowed[byte as usize],
                "grammar bans {byte:?} at this position"
            );
            let mut logits = vec![-10.0; 256];
            logits[byte as usize] = 10.0;
            let (token, next) = sampler
                .sample_with_grammar(&logits, &[], &vocab, &state)
                .expect("a constrained draw");
            assert_eq!(token as u8, byte);
            state = next;
        }
        assert!(state.is_complete());
        let output = String::from_utf8(target.to_vec()).unwrap();
        assert!(valid_json_output(&format, &output));
        assert!(!valid_json_output(&format, r#"{"city":"Hanoi"}"#));
    }

    #[test]
    fn a_streaming_schema_reply_keeps_every_emitted_prefix_and_completes() {
        let request = Json::parse(WEATHER_REQUEST).unwrap();
        let format = response_format_of(&request).unwrap();
        let text = br#"{"city":"Hanoi","temperature":22}"#;
        let mut state = grammar_state_of(&format);
        let mut shown = String::new();
        let grammar = format.grammar.as_ref().unwrap();
        for (index, _) in text.iter().enumerate() {
            let delta = std::str::from_utf8(&text[index..index + 1]).unwrap();
            assert!(
                advance_grammar(&mut state, delta),
                "rejected byte {delta:?}"
            );
            shown.push_str(delta);
            // Every frame is a JSON object on its own, and its accumulated content is a prefix
            // the grammar can still finish from.
            let frame = chunk("chatcmpl-1", 42, "qwen2", Some(&shown), None, None);
            assert!(Json::parse(&frame).is_ok());
            assert!(grammar.start().consume(shown.as_bytes()).is_some());
        }
        assert!(state.as_ref().is_some_and(|state| state.is_complete()));
        assert!(!advance_grammar(&mut state, ","));
    }

    #[test]
    fn schema_supports_enum_array_and_optional_properties() {
        let request = Json::parse(
            r#"{"response_format":{"type":"json_schema","json_schema":{"schema":{
                "type":"object",
                "properties":{
                    "mode":{"enum":["fast","slow"]},
                    "tags":{"type":"array","items":{"type":"string"}},
                    "note":{"type":"string"}
                },
                "required":["mode"]
            }}}}"#,
        )
        .unwrap();
        let format = response_format_of(&request).unwrap();
        let grammar = format.grammar.as_ref().expect("a compiled schema grammar");
        assert!(grammar.start().accepts(br#"{"mode":"fast"}"#));
        assert!(
            grammar
                .start()
                .accepts(br#"{"mode":"slow","tags":["a","b"]}"#)
        );
        assert!(!grammar.start().accepts(br#"{"mode":"medium"}"#));
        assert!(!grammar.start().accepts(br#"{"tags":[]}"#));
    }

    #[test]
    fn every_required_property_is_mandatory_after_reordering() {
        let request = Json::parse(
            r#"{"response_format":{"type":"json_schema","json_schema":{"schema":{
                "type":"object",
                "properties":{
                    "a":{"type":"number"},
                    "b":{"type":"string"},
                    "opt":{"type":"boolean"}
                },
                "required":["b","a"]
            }}}}"#,
        )
        .unwrap();
        let format = response_format_of(&request).unwrap();
        let grammar = format.grammar.as_ref().expect("a compiled schema grammar");
        assert!(grammar.start().accepts(br#"{"a":1,"b":"x"}"#));
        assert!(!grammar.start().accepts(br#"{"a":1}"#));
        assert!(!grammar.start().accepts(br#"{"b":"x"}"#));
        assert!(!valid_json_output(&format, r#"{"a":1}"#));
        assert!(grammar.start().accepts(br#"{"a":1,"b":"x","opt":true}"#));
    }

    #[test]
    fn schema_rejects_unsupported_or_incomplete_shapes() {
        let bodies = [
            r#"{"response_format":{"type":"json_schema","json_schema":{}}}"#,
            r#"{"response_format":{"type":"json_schema","json_schema":{"schema":{}}}}"#,
            r#"{"response_format":{"type":"json_schema","json_schema":{"schema":{"type":"object","required":["missing"]}}}}"#,
            r#"{"response_format":{"type":"json_schema","json_schema":{"schema":{"type":"object","properties":{"a":{"type":"tuple"}}}}}}"#,
            r#"{"response_format":{"type":"json_schema","json_schema":{"schema":{"type":"array","items":{"type":"string","enum":[]}}}}}"#,
        ];
        for body in bodies {
            let request = Json::parse(body).unwrap();
            assert!(response_format_of(&request).is_err(), "accepted {body}");
        }
    }

    #[test]
    fn json_validation_requires_one_complete_object() {
        assert!(is_json_object(r#"{"a":1}"#));
        assert!(!is_json_object("[1]"));
        assert!(!is_json_object(r#"{"a":1"#));
        assert!(!is_json_object("Hi"));
    }

    #[test]
    fn malformed_logit_bias_is_rejected() {
        for body in [
            r#"{"logit_bias":[1,2]}"#,
            r#"{"logit_bias":{"x":1}}"#,
            r#"{"logit_bias":{"7":"high"}}"#,
        ] {
            let request = Json::parse(body).unwrap();
            assert!(sampler_of(&request).is_err(), "accepted {body}");
        }
    }

    #[test]
    fn choices_get_distinct_seeds() {
        let base = SamplerConfig {
            seed: 7,
            ..SamplerConfig::default()
        };
        assert_eq!(seed_for_choice(base, 0).seed, 7);
        assert_eq!(seed_for_choice(base, 3).seed, 10);
        let last = SamplerConfig {
            seed: u64::MAX,
            ..base
        };
        assert_eq!(seed_for_choice(last, 1).seed, 0);
    }

    #[test]
    fn stream_frames_parse_as_json() {
        let frame = chunk("chatcmpl-1", 42, "qwen2", Some("hi \"there\""), None, None);
        let parsed = Json::parse(&frame).expect("valid frame");
        assert_eq!(
            parsed
                .get("choices")
                .and_then(Json::as_array)
                .and_then(|choices| choices[0].get("delta"))
                .and_then(|delta| delta.get("content"))
                .and_then(Json::as_str),
            Some("hi \"there\"")
        );
        let final_frame = chunk("chatcmpl-1", 42, "qwen2", None, Some("stop"), None);
        assert_eq!(
            Json::parse(&final_frame)
                .unwrap()
                .get("choices")
                .and_then(Json::as_array)
                .and_then(|choices| choices[0].get("finish_reason"))
                .and_then(Json::as_str),
            Some("stop")
        );
    }

    const TOOL_REQUEST: &str = r#"{
        "model":"qwen2",
        "messages":[
            {"role":"system","content":"Use tools."},
            {"role":"user","content":"Weather in Hanoi?"},
            {"role":"assistant","content":null,"tool_calls":[{"id":"call_prev","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Hanoi\"}"}}]},
            {"role":"tool","tool_call_id":"call_prev","content":"{\"temperature\":22}"}
        ],
        "tools":[{"type":"function","function":{"name":"get_weather","description":"Look it up",
            "parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],
        "tool_choice":{"type":"function","function":{"name":"get_weather"}},
        "stream":true
    }"#;

    #[test]
    fn an_openai_client_tool_request_parses() {
        let request = Json::parse(TOOL_REQUEST).expect("valid client payload");
        assert_eq!(tools_of(&request), Ok(true));
        assert!(request.get("stream").and_then(Json::as_bool).unwrap());
        let messages = messages_of(&request).expect("messages parse");
        assert_eq!(messages.len(), 4);
        assert_eq!(messages[2].content, "");
        assert_eq!(messages[3].role, vipera_tokenizer::Role::Tool);
        assert_eq!(messages[3].content, r#"{"temperature":22}"#);
        let no_calls = Json::parse(r#"{"messages":[{"role":"assistant","content":null}]}"#)
            .expect("valid JSON");
        assert!(messages_of(&no_calls).is_err());
    }

    #[test]
    fn tool_definitions_and_choices_are_validated() {
        assert_eq!(tools_of(&Json::parse("{}").unwrap()), Ok(false));
        assert!(tools_of(&Json::parse(r#"{"tool_choice":"auto"}"#).unwrap()).is_err());
        assert!(tools_of(&Json::parse(r#"{"tools":7}"#).unwrap()).is_err());
        for body in [
            r#"{"tools":[{"type":"object","function":{"name":"x"}}]}"#,
            r#"{"tools":[{"type":"function","function":{"parameters":{}}}]}"#,
            r#"{"tools":[{"type":"function","function":{"name":"a"}},{"type":"function","function":{"name":"a"}}]}"#,
            r#"{"tools":[{"type":"function","function":{"name":"a"}}],"tool_choice":{"type":"function","function":{"name":"b"}}}"#,
        ] {
            let request = Json::parse(body).unwrap();
            assert!(tools_of(&request).is_err(), "accepted {body}");
        }
        let required = Json::parse(
            r#"{"tools":[{"type":"function","function":{"name":"a"}}],"tool_choice":"required"}"#,
        )
        .unwrap();
        assert_eq!(tools_of(&required), Ok(true));
    }

    #[test]
    fn tagged_calls_follow_the_openai_response_shape() {
        let (visible, calls) = tool_view(
            "Checking.\n<|tool_call|>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Hanoi\"}}<|/tool_call|>Done.",
            true,
            "abc",
        )
        .unwrap();
        assert_eq!(visible, "Checking.\nDone.");
        let message = assistant_message(&visible, &calls);
        let parsed = Json::parse(&message).expect("valid assistant message");
        assert!(matches!(parsed.get("content"), Some(Json::Null)));
        let list = parsed
            .get("tool_calls")
            .and_then(Json::as_array)
            .expect("tool_calls");
        assert_eq!(list.len(), 1);
        let call = &list[0];
        assert_eq!(call.get("id").and_then(Json::as_str), Some("call_abc_0"));
        assert_eq!(call.get("type").and_then(Json::as_str), Some("function"));
        let function = call.get("function").expect("function");
        assert_eq!(
            function.get("name").and_then(Json::as_str),
            Some("get_weather")
        );
        let arguments = function
            .get("arguments")
            .and_then(Json::as_str)
            .expect("JSON-encoded arguments");
        assert_eq!(
            Json::parse(arguments)
                .unwrap()
                .get("city")
                .and_then(Json::as_str),
            Some("Hanoi")
        );
        let plain = Json::parse(&assistant_message("hi", &[])).unwrap();
        assert_eq!(plain.get("content").and_then(Json::as_str), Some("hi"));
        assert!(plain.get("tool_calls").is_none());
    }

    #[test]
    fn tool_stream_delta_is_an_openai_chunk() {
        let (_, calls) = tool_view(
            r#"<|tool_call|>{"name":"get_weather","arguments":{"city":"Hanoi"}}<|/tool_call|>"#,
            true,
            "abc",
        )
        .unwrap();
        let frame = tool_delta_chunk("chatcmpl-1", 42, "qwen2", 0, &calls);
        let parsed = Json::parse(&frame).expect("valid SSE frame");
        assert_eq!(
            parsed.get("object").and_then(Json::as_str),
            Some("chat.completion.chunk")
        );
        let choice = &parsed
            .get("choices")
            .and_then(Json::as_array)
            .expect("choices")[0];
        assert!(matches!(choice.get("finish_reason"), Some(Json::Null)));
        let delta = choice.get("delta").expect("delta");
        let entries = delta
            .get("tool_calls")
            .and_then(Json::as_array)
            .expect("tool_calls delta");
        assert_eq!(entries.len(), 1);
        let entry = &entries[0];
        assert_eq!(entry.get("index").and_then(Json::as_u32), Some(0));
        assert_eq!(entry.get("id").and_then(Json::as_str), Some("call_abc_0"));
        assert_eq!(entry.get("type").and_then(Json::as_str), Some("function"));
        let function = entry.get("function").expect("function");
        assert_eq!(
            function.get("name").and_then(Json::as_str),
            Some("get_weather")
        );
        assert!(
            Json::parse(
                function
                    .get("arguments")
                    .and_then(Json::as_str)
                    .expect("JSON-encoded arguments")
            )
            .is_ok()
        );
        // A request without tools produces exactly the old delta shape.
        let plain = Json::parse(&chunk("chatcmpl-1", 42, "qwen2", Some("hi"), None, None)).unwrap();
        let delta = &plain.get("choices").and_then(Json::as_array).unwrap()[0]
            .get("delta")
            .unwrap();
        assert!(delta.get("tool_calls").is_none());
    }

    #[test]
    fn partial_tool_tags_are_held_back_and_bad_calls_are_errors() {
        let (visible, calls) = tool_view("hello <|tool_ca", true, "abc").unwrap();
        assert_eq!(visible, "hello <|tool_ca");
        assert!(calls.is_empty());
        assert_eq!(hold_tool_tag_prefix(&visible), 6);
        assert_eq!(hold_tool_tag_prefix("hello world"), 11);
        assert!(tool_view("hello <|tool_call|>{}<|/tool_call|>", true, "abc").is_err());
        let (_, calls) = tool_view(
            r#"<|tool_call|>{"name":"f","arguments":"{\"a\":1}"}<|/tool_call|>"#,
            true,
            "abc",
        )
        .unwrap();
        assert_eq!(calls[0].arguments, r#"{"a":1}"#);
        let (visible, calls) = tool_view("<|tool_call|>x", false, "abc").unwrap();
        assert_eq!(visible, "<|tool_call|>x");
        assert!(calls.is_empty());
    }

    #[test]
    fn streaming_logprob_frames_stay_valid_json_with_non_finite_logits() {
        // Minimal GGUF: zero tensors and one metadata key holding a two-token vocabulary.
        let mut fixture = Vec::new();
        fixture.extend_from_slice(b"GGUF");
        fixture.extend_from_slice(&3u32.to_le_bytes());
        fixture.extend_from_slice(&0u64.to_le_bytes()); // tensor count
        fixture.extend_from_slice(&1u64.to_le_bytes()); // metadata count
        let key = "tokenizer.ggml.tokens";
        fixture.extend_from_slice(&(key.len() as u64).to_le_bytes());
        fixture.extend_from_slice(key.as_bytes());
        fixture.extend_from_slice(&9u32.to_le_bytes()); // array
        fixture.extend_from_slice(&8u32.to_le_bytes()); // string elements
        fixture.extend_from_slice(&2u64.to_le_bytes());
        for token in ["ok", "alt"] {
            fixture.extend_from_slice(&(token.len() as u64).to_le_bytes());
            fixture.extend_from_slice(token.as_bytes());
        }
        let file = GgufFile::parse(&fixture).expect("fixture parses");
        let tokenizer = Tokenizer::from_gguf(&file).expect("vocabulary loads");

        let entry = stream_logprob_json(
            &tokenizer,
            "ok",
            f32::NAN,
            &[(1, f32::INFINITY), (0, -0.5), (1, f32::NEG_INFINITY)],
        );
        let frame = chunk("chatcmpl-1", 42, "qwen2", Some("ok"), None, Some(&entry));
        assert!(!frame.contains("NaN"), "{frame}");
        assert!(!frame.contains("inf"), "{frame}");
        let parsed = Json::parse(&frame).expect("frame is valid JSON");
        let content = parsed
            .get("choices")
            .and_then(Json::as_array)
            .and_then(|choices| choices.first())
            .and_then(|choice| choice.get("logprobs"))
            .and_then(|logprobs| logprobs.get("content"))
            .and_then(Json::as_array)
            .expect("one logprob entry");
        assert_eq!(content.len(), 1);
        assert!(matches!(content[0].get("logprob"), Some(Json::Null)));
        let top = content[0]
            .get("top_logprobs")
            .and_then(Json::as_array)
            .expect("top logprobs");
        assert_eq!(top.len(), 3);
        assert!(matches!(top[0].get("logprob"), Some(Json::Null)));
        assert_eq!(top[1].get("logprob").and_then(Json::as_f64), Some(-0.5));
        assert!(matches!(top[2].get("logprob"), Some(Json::Null)));
    }

    #[test]
    fn n_defaults_to_one_and_is_capped_at_the_batch_size() {
        assert_eq!(choices_of(&Json::parse("{}").unwrap()), Ok(1));
        assert_eq!(choices_of(&Json::parse(r#"{"n":4}"#).unwrap()), Ok(4));
        assert!(choices_of(&Json::parse(r#"{"n":0}"#).unwrap()).is_err());
        assert!(choices_of(&Json::parse(r#"{"n":5}"#).unwrap()).is_err());
    }

    #[test]
    fn stop_accepts_a_string_or_an_array() {
        let request = Json::parse(r#"{"stop":"\n\n"}"#).unwrap();
        assert_eq!(stop_sequences_of(&request).unwrap(), vec!["\n\n"]);
        let request = Json::parse(r#"{"stop":["a","b"]}"#).unwrap();
        assert_eq!(stop_sequences_of(&request).unwrap(), vec!["a", "b"]);
        let request = Json::parse("{}").unwrap();
        assert!(stop_sequences_of(&request).unwrap().is_empty());
    }

    #[test]
    fn stop_rejects_more_than_four_sequences_or_a_bad_type() {
        let request = Json::parse(r#"{"stop":["a","b","c","d","e"]}"#).unwrap();
        assert!(stop_sequences_of(&request).is_err());
        let request = Json::parse(r#"{"stop":7}"#).unwrap();
        assert!(stop_sequences_of(&request).is_err());
    }

    #[test]
    fn stop_cuts_at_the_earliest_match() {
        let stops = vec!["STOP".to_owned(), "TOP".to_owned()];
        assert_eq!(without_stop("abcSTOPdef", &stops), ("abc", true));
        assert_eq!(without_stop("abcdef", &stops), ("abcdef", false));
    }

    #[test]
    fn streaming_holds_back_a_partial_stop() {
        let stops = vec!["world".to_owned()];
        // Four trailing bytes could still become "world"; only "hello" is safe.
        assert_eq!(emit_boundary("hello wor", 0, &stops, false), 5);
        // A finished turn emits everything, because no stop occurred.
        assert_eq!(emit_boundary("hello wor", 0, &stops, true), 9);
        // The hold-back never splits a UTF-8 character.
        assert_eq!(emit_boundary("aé", 0, &["xyz".to_owned()], false), 1);
    }

    #[test]
    fn include_usage_requires_a_true_flag() {
        let parse = |body: &str| include_usage_of(&Json::parse(body).unwrap());
        assert!(parse(r#"{"stream_options":{"include_usage":true}}"#));
        assert!(!parse(r#"{"stream_options":{"include_usage":false}}"#));
        assert!(!parse(r#"{"stream_options":{}}"#));
        assert!(!parse("{}"));
        assert!(!parse(r#"{"stream_options":{"include_usage":"yes"}}"#));
    }

    #[test]
    fn usage_chunk_has_no_choices_and_counts_tokens() {
        let frame = usage_chunk("chatcmpl-1", 42, "qwen2", "chat.completion.chunk", 5, 3);
        let parsed = Json::parse(&frame).expect("valid frame");
        assert_eq!(
            parsed
                .get("choices")
                .and_then(Json::as_array)
                .map(<[Json]>::len),
            Some(0)
        );
        let usage = parsed.get("usage").expect("usage present");
        assert_eq!(usage.get("prompt_tokens").and_then(Json::as_u32), Some(5));
        assert_eq!(
            usage.get("completion_tokens").and_then(Json::as_u32),
            Some(3)
        );
        assert_eq!(usage.get("total_tokens").and_then(Json::as_u32), Some(8));
    }

    #[test]
    fn completion_frames_parse_as_json() {
        let frame = completion_chunk("cmpl-1", 42, "qwen2", Some("hi"), None, None);
        let parsed = Json::parse(&frame).expect("valid frame");
        assert_eq!(
            parsed.get("object").and_then(Json::as_str),
            Some("text_completion")
        );
        assert_eq!(
            parsed
                .get("choices")
                .and_then(Json::as_array)
                .and_then(|choices| choices[0].get("text"))
                .and_then(Json::as_str),
            Some("hi")
        );
        let final_frame = completion_chunk("cmpl-1", 42, "qwen2", None, Some("stop"), None);
        assert_eq!(
            Json::parse(&final_frame)
                .unwrap()
                .get("choices")
                .and_then(Json::as_array)
                .and_then(|choices| choices[0].get("finish_reason"))
                .and_then(Json::as_str),
            Some("stop")
        );
    }
}
