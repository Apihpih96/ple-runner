"""serve_gemma.bench counts reasoning_content as output (V16: both split modes judged not sane)."""
import importlib.util, os
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("sg", os.path.join(HERE, "..", "kaggle", "serve_gemma.py"))
sg = importlib.util.module_from_spec(spec); spec.loader.exec_module(sg)
sg.log = lambda *a: None
words = " ".join(f"w{i}" for i in range(60))
def fake(msg):
    return lambda *a, **k: {"usage": {"prompt_tokens": 5749}, "timings": {"prompt_per_second": 1690.8, "predicted_per_second": 57.0},
                            "choices": [{"message": msg}]}
sg.get = fake({"content": "", "reasoning_content": words}); assert sg.bench("k")["sane"]
sg.get = fake({"content": words}); assert sg.bench("k")["sane"]
sg.get = fake({"content": "ok ok ok"}); assert not sg.bench("k")["sane"]
sg.get = fake({}); assert not sg.bench("k")["sane"]
print("test_bench_sane: pass")
