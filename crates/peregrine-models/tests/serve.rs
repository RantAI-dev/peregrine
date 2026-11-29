use std::process::Command;
use std::sync::Arc;

use peregrine_core::constrain::{Constraint, Schema};
use peregrine_core::gguf::{Format, Gguf};
use peregrine_core::json::Value as CoreValue;
use peregrine_core::kv::KvPrec;
use peregrine_core::model::Model;
use peregrine_core::serve::{Engine, SlotCfg};

mod support;
use support::models::{write_dense, Dense};

fn cfg(max_tokens: usize) -> SlotCfg {
    SlotCfg {
        max_tokens,
        ..SlotCfg::default()
    }
}

/// The model these tests run against: `PEREGRINE_MODEL`, else `models/Qwen3-1.7B-Q4_K_M.gguf`.
fn model() -> Option<Arc<Model>> {
    let p = match std::env::var_os("PEREGRINE_MODEL") {
        Some(p) => std::path::PathBuf::from(p),
        None => std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/Qwen3-1.7B-Q4_K_M.gguf"),
    };
    p.exists().then(|| peregrine_models::open(&p).ok())?
}

/// Two users served together must each get exactly the text they would get alone.
#[test]
fn users_served_together_get_what_they_would_get_alone() {
    let Some(m) = model() else {
        eprintln!("skipped: set PEREGRINE_MODEL");
        return;
    };
    let prompts = [
        vec![1u32, 450, 29871, 13, 5618],
        vec![1u32, 910, 338, 263, 1243],
    ];
    let steps = 8;
    let solo: Vec<String> = prompts
        .iter()
        .map(|p| {
            let mut e = Engine::new(m.clone(), 3, 256, 1, KvPrec::F16, 0);
            e.admit(p.clone(), cfg(steps)).unwrap();
            let mut text = String::new();
            while e.active() > 0 {
                for em in e.step() {
                    text.push_str(&em.text);
                }
            }
            text
        })
        .collect();

    let mut e = Engine::new(m.clone(), 3, 256, 2, KvPrec::F16, 1 << 26);
    let a = e.admit(prompts[0].clone(), cfg(steps)).unwrap();
    let b = e.admit(prompts[1].clone(), cfg(steps)).unwrap();
    let (mut ta, mut tb) = (String::new(), String::new());
    while e.active() > 0 {
        for em in e.step() {
            if em.slot == a {
                ta.push_str(&em.text);
            } else if em.slot == b {
                tb.push_str(&em.text);
            }
        }
    }
    assert_eq!(ta, solo[0], "user A's text changed when sharing the engine");
    assert_eq!(tb, solo[1], "user B's text changed when sharing the engine");
    assert!(
        e.decode_rows > e.decode_steps,
        "the users never shared a pass"
    );
}

/// A user that arrives while another is already decoding joins the batch and is served correctly.
#[test]
fn a_user_can_arrive_mid_flight() {
    let Some(m) = model() else {
        eprintln!("skipped: set PEREGRINE_MODEL");
        return;
    };
    let late = vec![1u32, 910, 338, 263, 1243];
    let mut solo = Engine::new(m.clone(), 3, 256, 1, KvPrec::F16, 0);
    solo.admit(late.clone(), cfg(6)).unwrap();
    let mut want = String::new();
    while solo.active() > 0 {
        for em in solo.step() {
            want.push_str(&em.text);
        }
    }

    let mut e = Engine::new(m.clone(), 3, 256, 2, KvPrec::F16, 1 << 26);
    let first = e.admit(vec![1u32, 450, 29871, 13, 5618], cfg(20)).unwrap();
    for _ in 0..6 {
        e.step();
    }
    let second = e.admit(late, cfg(6)).unwrap();
    let mut got = String::new();
    while e.active() > 0 {
        for em in e.step() {
            if em.slot == second {
                got.push_str(&em.text);
            }
        }
    }
    assert_eq!(
        got, want,
        "a user that arrived later was served differently"
    );
    assert!(first != second);
}

/// A second user whose prompt begins like the first one's does not prefill that beginning again.
#[test]
fn a_shared_beginning_is_prefilled_once_for_everyone() {
    let Some(m) = model() else {
        eprintln!("skipped: set PEREGRINE_MODEL");
        return;
    };
    // A long shared opening (a system prompt), then a different question each.
    let opening: Vec<u32> = (0..80).map(|i| ((i * 13) % 900 + 11) as u32).collect();
    let run = |e: &mut Engine, tail: u32| {
        let mut p = opening.clone();
        p.push(tail);
        let id = e.admit(p, cfg(3)).unwrap();
        let mut text = String::new();
        while e.active() > 0 {
            for em in e.step() {
                if em.slot == id {
                    text.push_str(&em.text);
                }
            }
        }
        text
    };
    let mut e = Engine::new(m.clone(), 3, 256, 1, KvPrec::F16, 1 << 26);
    run(&mut e, 5618);
    let before = e.stats.bytes_weights;
    let second = run(&mut e, 6324);
    let (entries, _, hits, saved) = e.prefix_stats();
    assert!(
        entries > 0 && hits > 0,
        "the second user did not restore a prefix"
    );
    assert!(
        saved as usize >= opening.len() - 1,
        "only {saved} positions were reused"
    );
    // With the opening already in the cache, the second user's prefill is a chunk of weights, not three.
    let second_cost = e.stats.bytes_weights - before;
    assert!(
        second_cost < before,
        "the second user read as many weights as the first ({second_cost} vs {before})"
    );
    // And it is still the right answer: the same question on a cold engine gives the same text.
    let mut cold = Engine::new(m, 3, 256, 1, KvPrec::F16, 0);
    assert_eq!(
        run(&mut cold, 6324),
        second,
        "a restored prefix changed the answer"
    );
}

/// Marker for the child process that exercises the `PEREGRINE_MIX=0` schedule: the engine
/// reads that option once per process, so the two paths cannot share a test process.
const CHILD: &str = "PEREGRINE_T04_CHILD";

fn prefix_while_decoding_scenario() {
    let Some(m) = model() else {
        eprintln!("skipped: set PEREGRINE_MODEL");
        return;
    };
    // A long shared opening (a system prompt) and a different question each. The first
    // request keeps decoding long after its prompt is in the cache.
    let opening: Vec<u32> = (0..96).map(|i| ((i * 13) % 900 + 11) as u32).collect();
    let mut a = opening.clone();
    a.push(5618);
    let mut b = opening.clone();
    b.push(6324);
    let steps = 6;

    let mut e = Engine::new(m.clone(), 3, 256, 2, KvPrec::F16, 1 << 26);
    let aid = e.admit(a, cfg(40)).unwrap();
    // Wait until A has begun to decode, not merely to prefill.
    for _ in 0..64 {
        if e.decode_steps > 0 {
            break;
        }
        e.step();
    }
    assert!(e.decode_steps > 0, "A never began decoding");
    let (entries, _, hits0, _) = e.prefix_stats();
    assert!(
        entries > 0,
        "A's prompt was not checkpointed when its prefill completed"
    );
    assert!(e.active() == 1, "A finished before B arrived");

    // B arrives while A is actively decoding. Its restore must happen now, not after A leaves.
    let bid = e.admit(b.clone(), cfg(steps)).unwrap();
    let (_, _, hits1, saved) = e.prefix_stats();
    assert!(
        hits1 > hits0,
        "B did not restore a prefix while A was still decoding"
    );
    assert!(
        saved as usize >= opening.len() - 1,
        "B reused too few positions"
    );
    assert!(
        e.active() == 2 && e.decode_steps > 0,
        "A was not still decoding"
    );

    let mut got = Vec::new();
    for _ in 0..128 {
        if got.len() >= steps {
            break;
        }
        for em in e.step() {
            if em.slot == bid {
                got.push(em.token);
            }
        }
    }
    assert_eq!(got.len(), steps, "B did not produce its tokens");

    // The same request on a cold engine, with no prefix store at all, must say exactly the same.
    let mut cold = Engine::new(m.clone(), 3, 256, 1, KvPrec::F16, 0);
    let cid = cold.admit(b, cfg(steps)).unwrap();
    let mut want = Vec::new();
    while cold.active() > 0 {
        for em in cold.step() {
            if em.slot == cid {
                want.push(em.token);
            }
        }
    }
    assert_eq!(got, want, "the early prefix changed B's greedy tokens");
    assert_ne!(aid, bid);
}

/// The prompt prefix is shared with a request that arrives while the first is still decoding
/// (T04): A's checkpoint exists before A finishes, B restores it at admission, and B's greedy
/// tokens are bit-identical to a cold run. Both schedules are covered.
#[test]
fn prefix_is_reused_while_first_request_is_still_decoding() {
    if std::env::var_os(CHILD).is_none() {
        prefix_while_decoding_scenario();
        let exe = std::env::current_exe().expect("the test executable");
        let status = Command::new(exe)
            .args([
                "--exact",
                "prefix_is_reused_while_first_request_is_still_decoding",
                "--nocapture",
            ])
            .env("PEREGRINE_MIX", "0")
            .env(CHILD, "1")
            .status()
            .expect("run the PEREGRINE_MIX=0 child");
        assert!(status.success(), "the PEREGRINE_MIX=0 path failed");
    } else {
        assert_eq!(
            std::env::var("PEREGRINE_MIX").as_deref(),
            Ok("0"),
            "the child must run the alternating schedule"
        );
        prefix_while_decoding_scenario();
    }
}

#[test]
fn a_full_engine_refuses_and_a_cancelled_slot_frees_its_room() {
    let Some(m) = model() else {
        eprintln!("skipped: set PEREGRINE_MODEL");
        return;
    };
    let mut e = Engine::new(m.clone(), 2, 128, 1, KvPrec::F16, 0);
    let a = e.admit(vec![1u32, 450, 29871], cfg(4)).unwrap();
    let refused = e.admit(vec![1u32, 450], cfg(4));
    assert!(refused.is_err(), "a full engine admitted a second request");
    assert_eq!(
        refused.unwrap_err().0,
        vec![1u32, 450],
        "the prompt is handed back"
    );
    e.cancel(a);
    assert_eq!(e.active(), 0);
    assert!(
        e.admit(vec![1u32, 450], cfg(4)).is_ok(),
        "cancelling did not free the slot"
    );
    // A prompt longer than the context is refused rather than truncated.
    let mut small = Engine::new(m.clone(), 2, 32, 1, KvPrec::F16, 0);
    assert!(small.admit(vec![7u32; 64], cfg(4)).is_err());
}

/// T07: a constrained reply whose schema admits only `"abc"` is a run of
/// forced tokens. It must be the same tokens greedy and sampled, with and
/// without the forced-token fast-forward. The pass count must drop.
#[test]
fn constrained_forced_run_fast_forward_is_bit_identical() {
    let dir = std::env::temp_dir().join(format!(
        "peregrine-constrain-fast-forward-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let path = write_dense(&dir, "qwen2", Format::F16, 71, Dense::default());
    let m = Arc::new(Gguf::open(&path).and_then(peregrine_models::load).unwrap());

    const SCHEMA: &str = r#"{"const":"abc"}"#;
    let prompt: Vec<u32> = (0..20u32).map(|i| b'a' as u32 + i % 7).collect();
    let run = |temp: f32, fast: bool| {
        let mut e = Engine::new(m.clone(), 2, 128, 1, KvPrec::F16, 0);
        e.set_constrained_fast_forward(fast);
        let cfg = SlotCfg {
            temperature: temp,
            seed: 7,
            max_tokens: 24,
            stop: vec![257],
            constraint: Some(Arc::new(Constraint::from_schema(Schema::new(
                CoreValue::parse(SCHEMA).unwrap(),
            )))),
            ..SlotCfg::default()
        };
        e.admit(prompt.clone(), cfg).unwrap();
        let mut ids = Vec::new();
        while e.active() > 0 {
            for em in e.step() {
                ids.push(em.token);
            }
        }
        (ids, e.decode_steps)
    };

    for temp in [0.0, 0.7] {
        let (off, off_steps) = run(temp, false);
        let (on, on_steps) = run(temp, true);
        assert_eq!(
            on, off,
            "temperature {temp}: the fast-forward changed tokens"
        );
        assert!(
            on_steps < off_steps,
            "temperature {temp}: no pass was saved ({on_steps} vs {off_steps})"
        );
        // The schema's forced opening must be present in both paths.
        assert_eq!(
            &off[..5],
            b"\"abc\"".iter().map(|&b| b as u32).collect::<Vec<_>>()
        );
    }
}
