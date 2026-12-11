"""Check every template against the harness.

Usage: python test_templates.py <work folder> [--train STEPS]
Makes one AI folder per template with generated sample data, runs the smoke
test, and with --train also a short real run (V1) so you can see the loss drop.
"""
import json
import os
import random
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATES = os.path.join(HERE, "neuronyard", "templates")

GREETINGS = ["Hi!", "Hello there.", "Hey, who are you?", "Good morning!", "Yo."]
REPLIES = ["Hi! I'm a small chatbot trained in NeuronYard.", "Hello! Nice to meet you.",
           "Hey! I'm your own AI.", "Good morning to you too!", "Hey there."]
FACTS = [("What is 2 + 2?", "2 + 2 is 4."), ("What color is the sky?", "On a clear day the sky is blue."),
         ("How many legs does a spider have?", "A spider has eight legs."),
         ("Tell me a joke.", "Why did the scarecrow win an award? He was outstanding in his field."),
         ("How was your day?", "Pretty good! I spent it learning from your data."),
         ("What's the capital of France?", "The capital of France is Paris.")]
GOOD = ["loved", "great", "fantastic", "wonderful", "excellent", "amazing", "happy with"]
BAD = ["hated", "terrible", "awful", "broken", "disappointing", "a waste of money", "angry about"]
THINGS = ["this phone", "the movie", "my new shoes", "the hotel", "this book", "the delivery"]


def make_chat(path, n=600):
    rng = random.Random(1)
    with open(path, "w", encoding="utf-8") as f:
        for _ in range(n):
            if rng.random() < 0.4:
                i = rng.randrange(len(GREETINGS))
                q, a = GREETINGS[i], REPLIES[i]
            else:
                q, a = rng.choice(FACTS)
            f.write(json.dumps({"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]}) + "\n")


def make_reviews(path, n=2000):
    rng = random.Random(2)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write("text,label\n")
        for _ in range(n):
            pos = rng.random() < 0.5
            word = rng.choice(GOOD if pos else BAD)
            f.write(f"\"I {word} {rng.choice(THINGS)}, honestly.\",{'positive' if pos else 'negative'}\n")


CASES = {
    "chatbot_scratch": ("chat.jsonl", make_chat, {"size": "tiny", "context": 128}, {"batch_size": 32, "lr": 1e-3}),
    "text_classifier": ("reviews.csv", make_reviews, {"width": 128, "layers": 2, "heads": 4, "max_len": 96}, {"batch_size": 32, "lr": 5e-4}),
    "chatbot_finetune": ("chat.jsonl", make_chat, {"base_model": "Qwen/Qwen2.5-0.5B-Instruct", "lora_rank": 8, "max_len": 256}, {"batch_size": 8, "lr": 2e-4}),
}


def main():
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8", errors="replace")
    work = os.path.abspath(sys.argv[1])
    steps = int(sys.argv[sys.argv.index("--train") + 1]) if "--train" in sys.argv else 0
    only = [a for a in sys.argv[2:] if a in CASES]
    py = sys.executable
    ok = True
    for name, (fname, maker, model, train) in CASES.items():
        if only and name not in only:
            continue
        d = os.path.join(work, name)
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
        maker(os.path.join(d, fname))
        shutil.copy(os.path.join(TEMPLATES, name + ".py"), os.path.join(d, "ai.py"))
        cfg = {"name": f"Test {name}", "kind": name,
               "cfg": {"data": {"source": "local", "path": os.path.join(d, fname)}, "model": model,
                       "train": {**train, "steps": steps or 100, "eval_every": max(10, (steps or 100) // 4), "device": "auto"}}}
        with open(os.path.join(d, "neuronyard.json"), "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)
        for args in (["--smoke"],) + ((["--version", "1"],) if steps else ()):
            print(f"\n===== {name} {' '.join(args)}", flush=True)
            r = subprocess.run([py, "-m", "neuronyard.runner", "--ai", d, *args], cwd=HERE,
                               capture_output=True, text=True, encoding="utf-8", errors="replace")
            events = [json.loads(l[5:]) for l in r.stdout.splitlines() if l.startswith("@@NY ")]
            for l in r.stdout.splitlines():
                if not l.startswith("@@NY "):
                    print("   ", l)
            done = [e for e in events if e["type"] == "done"]
            evals = [e for e in events if e["type"] == "eval"]
            samples = [e for e in events if e["type"] == "samples"]
            if r.returncode or not done:
                ok = False
                print("FAILED", r.stderr[-3000:])
                continue
            print("  result:", done[-1]["status"], {k: round(v, 4) for k, v in done[-1]["metrics"].items()})
            if len(evals) > 1:
                print("  first eval:", evals[0]["metrics"], " last eval:", evals[-1]["metrics"])
            for s in (samples[-1]["samples"] if samples else []):
                print(f"  > {s['prompt']!r} -> {s['output'][:120]!r}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
