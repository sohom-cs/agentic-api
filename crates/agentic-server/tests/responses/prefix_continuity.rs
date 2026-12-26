//! Where a continued turn stops sharing the prompt of the turn before it.
//!
//! A model server reuses the KV of a prompt that starts like an earlier one. Within a turn, each upstream request starts
//! with the request before it plus the model's answer. After a gateway-executed call the next turn does not, because it
//! is rebuilt from the public items. This test pins which parts differ; a fix removes them from the list.

use std::sync::Arc;

use agentic_core::executor::{ConversationHandler, ResponseHandler};
use agentic_core::storage::{ConversationStore, ResponseStore};
use agentic_core::test_support::TestContext;
use agentic_core::tool::WebSearchHandler;
use axum::{Json, Router, routing::get};
use serde_json::{Value, json};
use tokio::net::TcpListener;

use super::common::{spawn_forecast_mcp, spawn_gateway};
use super::{create_conversation, spawn_mock_vllm_json_capture_sequence, storage_backed_state};

/// How a client continues: by response ID, in a conversation, or by sending
/// every item again.
#[derive(Clone, Copy, Debug)]
enum Link {
    PreviousResponse,
    Conversation,
    Resend,
}

/// An item without the fields that no chat template renders.
fn rendered(item: &Value) -> Value {
    let mut item = item.clone();
    let Some(fields) = item.as_object_mut() else {
        return item;
    };
    fields.remove("id");
    fields.remove("status");
    fields.retain(|_, value| !value.is_null() && value.as_array().is_none_or(|list| !list.is_empty()));
    if fields.contains_key("role") {
        fields.remove("type");
    }
    if let Some(arguments) = fields
        .get("arguments")
        .and_then(Value::as_str)
        .and_then(|text| serde_json::from_str(text).ok())
    {
        fields.insert("arguments".to_owned(), arguments);
    }
    if let Some(Value::Array(parts)) = fields.get_mut("content") {
        let texts: Vec<&str> = parts.iter().filter_map(|part| part["text"].as_str()).collect();
        if texts.len() == parts.len() {
            let text = texts.concat();
            fields.insert("content".to_owned(), Value::String(text));
        }
    }
    item
}

fn input_items(request: &Value) -> Vec<Value> {
    match &request["input"] {
        Value::Array(items) => items.iter().map(rendered).collect(),
        text => vec![json!({"role": "user", "content": text})],
    }
}

/// How `next` departs from `previous` followed by the model's `answer`: "call ID" matters to chat templates that print
/// it, everything after it to all of them.
fn departures(previous: &Value, answer: &Value, next: &Value) -> Vec<&'static str> {
    let mut found = Vec::new();
    if ["instructions", "tools"]
        .iter()
        .any(|key| previous.get(key) != next.get(key))
    {
        found.push("instructions or tools");
    }
    let mut expected = input_items(previous);
    expected.extend(answer.as_array().into_iter().flatten().map(rendered));
    let mut actual = input_items(next);
    actual.truncate(expected.len());
    let ids = |items: &[Value]| {
        items
            .iter()
            .map(|item| item.get("call_id").cloned())
            .collect::<Vec<_>>()
    };
    if ids(&expected) != ids(&actual) {
        found.push("call ID");
    }
    for item in expected.iter_mut().chain(&mut actual) {
        if let Some(fields) = item.as_object_mut() {
            fields.remove("call_id");
        }
    }
    if let Some((expected, actual)) = expected
        .iter()
        .zip(&actual)
        .find(|(expected, actual)| expected != actual)
    {
        found.push(if expected["type"] == actual["type"] {
            "content"
        } else {
            "order"
        });
    } else if actual.len() < expected.len() {
        found.push("missing items");
    }
    found
}

fn message(text: &str) -> Value {
    json!({"type": "message", "id": format!("msg_{text}"), "role": "assistant", "status": "completed",
           "content": [{"type": "output_text", "text": text, "annotations": []}]})
}

fn reasoning(text: &str) -> Value {
    json!({"type": "reasoning", "id": format!("rs_{text}"), "summary": [],
           "content": [{"type": "reasoning_text", "text": text}]})
}

fn call(name: &str, call_id: &str) -> Value {
    json!({"type": "function_call", "id": format!("fc_{call_id}"), "call_id": call_id, "name": name,
           "arguments": "{\"city\":\"Oslo\"}", "status": "completed"})
}

fn call_output(call_id: &str) -> Value {
    json!({"type": "function_call_output", "call_id": call_id, "output": "4 degrees"})
}

fn search_call(call_id: &str) -> Value {
    json!({"type": "function_call", "id": format!("fc_{call_id}"), "call_id": call_id, "name": "web_search",
           "arguments": "{\"queries\": [\"rust async\"]}", "status": "completed"})
}

async fn spawn_search() -> String {
    let result = json!({"results": {"web": [{"url": "https://example.com/rust", "title": "Rust async guide",
        "description": "A useful guide", "snippets": ["Use async carefully."]}], "news": []}, "metadata": {"query": "rust async"}});
    let app = Router::new().route("/v1/search", get(move || async move { Json(result) }));
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("mock search socket");
    let address = listener.local_addr().expect("mock search address");
    tokio::spawn(async move { axum::serve(listener, app).await.expect("mock search server") });
    format!("http://{address}")
}

/// Sends the turns and returns how each upstream request departs from the one before it.
async fn upstream_departures(link: Link, tools: &Value, turns: &[Value], answers: &[Value]) -> Vec<Vec<&'static str>> {
    let bodies = answers
        .iter()
        .map(|output| {
            json!({"id": "mock_id", "object": "response", "status": "completed", "model": "test",
                   "created_at": 0, "output": output})
        })
        .collect();
    let (llm_url, requests, llm) = spawn_mock_vllm_json_capture_sequence(bodies).await;
    let mut fixture = storage_backed_state(&llm_url).await;
    let http = Arc::new(reqwest::Client::new());
    fixture.state.exec_ctx = Arc::new(
        TestContext::new(llm_url.clone())
            .handlers(
                ConversationHandler::new(ConversationStore::new(Arc::clone(&fixture.pool))),
                ResponseHandler::new(ResponseStore::new(Arc::clone(&fixture.pool))),
            )
            .client(Arc::clone(&http))
            .gateway_executor(Arc::new(WebSearchHandler::with_api_key(
                http,
                "key".to_owned(),
                &spawn_search().await,
            )))
            .build()
            .await,
    );
    let (gateway_url, gateway) = spawn_gateway(fixture.state.clone()).await;
    let client = reqwest::Client::new();
    let conversation = create_conversation(&client, &gateway_url).await;
    let mut previous: Option<String> = None;
    let mut history = Vec::new();
    for turn in turns {
        let mut body = json!({"model": "test", "store": true, "stream": false, "tools": tools, "input": turn,
                              "instructions": "Answer briefly."});
        match link {
            Link::PreviousResponse => {
                if let Some(id) = &previous {
                    body["previous_response_id"] = json!(id);
                }
            }
            Link::Conversation => body["conversation"] = json!(conversation),
            Link::Resend => {
                history.extend(turn.as_array().cloned().unwrap_or_default());
                body["input"] = json!(history);
                body["store"] = json!(false);
            }
        }
        let response = client
            .post(format!("{gateway_url}/v1/responses"))
            .json(&body)
            .send()
            .await
            .expect("response request");
        let status = response.status();
        let body: Value = response.json().await.expect("response body");
        assert_eq!(status, 200, "{link:?}: {body}");
        previous = body["id"].as_str().map(str::to_owned);
        history.extend(body["output"].as_array().cloned().unwrap_or_default());
    }
    let requests = requests.lock().await;
    assert_eq!(
        requests.len(),
        answers.len(),
        "{link:?}: one upstream request per answer"
    );
    let found = (1..requests.len())
        .map(|n| departures(&requests[n - 1], &answers[n - 1], &requests[n]))
        .collect();
    gateway.abort();
    llm.abort();
    found
}

/// Name, tools, client turns, model answers, and what differs in the request of the last turn.
type Case = (&'static str, Value, Vec<Value>, Vec<Value>, Vec<&'static str>);

/// The first turn's upstream requests extend each other. The request of the turn after it should too: the last column is
/// what differs there today.
#[tokio::test]
async fn test_the_turn_after_a_gateway_call_leaves_the_prompt_before_it() {
    let user =
        |text: &str| json!([{"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}]);
    let function = json!([{"type": "function", "name": "forecast", "description": "Forecast a city.", "strict": false,
                           "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}]);
    let mcp = json!([{"type": "mcp", "server_label": "stub", "server_url": spawn_forecast_mcp().await,
                      "require_approval": "never"}]);
    let search = json!([{"type": "web_search"}]);
    let hosted = |call_id: &str| call("mcp__stub__forecast", call_id);
    let (last, done) = (json!([message("b")]), json!([message("a")]));
    let turns = vec![user("one"), user("two")];
    let cases: Vec<Case> = vec![
        (
            "reasoning and text",
            json!([]),
            turns.clone(),
            vec![json!([reasoning("think"), message("a")]), last.clone()],
            vec![],
        ),
        (
            "two client calls",
            function,
            vec![user("one"), json!([call_output("c1"), call_output("c2")]), user("two")],
            vec![
                json!([reasoning("think"), call("forecast", "c1"), call("forecast", "c2")]),
                done.clone(),
                last.clone(),
            ],
            vec![],
        ),
        (
            "an MCP call",
            mcp.clone(),
            turns.clone(),
            vec![json!([reasoning("think"), hosted("c1")]), done.clone(), last.clone()],
            vec!["call ID"],
        ),
        (
            "two MCP rounds",
            mcp.clone(),
            turns.clone(),
            vec![
                json!([reasoning("first"), hosted("c1")]),
                json!([reasoning("second"), hosted("c2")]),
                done.clone(),
                last.clone(),
            ],
            vec!["call ID"],
        ),
        (
            "two MCP calls in one round",
            mcp,
            turns.clone(),
            vec![
                json!([reasoning("think"), hosted("c1"), hosted("c2")]),
                done.clone(),
                last.clone(),
            ],
            vec!["call ID", "order"],
        ),
        (
            "a web search",
            search,
            turns,
            vec![json!([reasoning("think"), search_call("c1")]), done, last],
            vec!["call ID", "content"],
        ),
    ];
    for (name, tools, turns, answers, expected) in &cases {
        for link in [Link::PreviousResponse, Link::Conversation, Link::Resend] {
            let mut found = upstream_departures(link, tools, turns, answers).await;
            let next_turn = found.pop().expect("at least two upstream requests");
            assert!(
                found.iter().all(Vec::is_empty),
                "{name}, {link:?}, within the turn: {found:?}"
            );
            assert_eq!(&next_turn, expected, "{name}, {link:?}, next turn");
        }
    }
}
