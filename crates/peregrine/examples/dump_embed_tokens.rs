//! Print the token ids `peregrine embed` feeds for each text (one per line of a JSON array).
//!
//! A one-off comparison helper with llama.cpp's `/tokenize`; not part of the CLI.
fn main() {
    let mut a = std::env::args().skip(1);
    let model = a.next().expect("model");
    let list = a.next().expect("texts json");
    let model = peregrine_models::open(std::path::Path::new(&model)).expect("open");
    let text = std::fs::read_to_string(list).unwrap();
    let texts: Vec<String> = serde_json::from_str(&text).unwrap();
    let out: Vec<(usize, Vec<u32>)> = texts
        .iter()
        .enumerate()
        .map(|(i, t)| (i, model.tk.encode_embedding(t)))
        .collect();
    println!("{}", serde_json::to_string(&out).unwrap());
}
