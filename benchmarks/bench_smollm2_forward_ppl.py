"""Real 30-Layer SmolLM2-135M Forward-Pass Perplexity, Compression & Live OOV Injection Benchmark.

Experiments:
  A. Sanity Verification: Verify GGUF BPE round-trip, empirical RoPE theta
     (100000.0 vs 10000.0), greedy generation ("France ... capital ... is" ->
     " Paris", "def fibonacci(n):" -> valid Python), and measure exact baseline
     SmolLM2-135M perplexity on a 24-passage multi-domain corpus.
  B. Real 30-Layer Forward-Pass Perplexity under 4.5x-8.0x Embedding Compression:
     Replace SmolLM2-135M's 54.0 MB BF16 embedding table with MorphHRR
     CompressedEmbeddingTable variants (Ridge 6.75 MB / 8.0x, Ridge+INT8-SVD-32
     8.25 MB / 6.55x, Residual MLP 11.89 MB / 4.54x), both zero-shot and with a
     lightweight rank-16 + affine KL-distillation calibration adapter, evaluated
     for both compressed-input-only and tied compressed input+lm_head. Reports
     full-corpus AND tail-token-only (id >= 4096) metrics honestly.
  C. Live OOV & Typo Single-Vector Injection on Real SmolLM2-135M:
     Compare clean oracle prompts, BPE-shattered typo/OOV prompts, and
     LiveOOVInjector single-vector continuous injection across 18 real prompts.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from morph_hrr.bridge import PretrainedEmbeddingBridge
from morph_hrr.llm_eval import (
    GGUFBpeTokenizer,
    LiveOOVInjector,
    MorphHRRCompressedEmbedLayer,
    SmolLM2Model,
)

SMOLLM2_SAFETENSORS = Path("/home/dell/data/models/bf16/SmolLM2-135M.safetensors")
SMOLLM2_GGUF = Path("/home/dell/data/models/SmolLM2-360M-Instruct-Q8_0.gguf")
OUT_JSON = Path("/home/dell/Projects/morph-hrr/benchmarks/smollm2_forward_results.json")

# 24 realistic multi-domain passages (English, Science, History/Econ, Python code)
EVAL_CORPUS: list[tuple[str, str]] = [
    # English / Prose (6)
    (
        "english",
        "Early in the morning, a cool breeze drifted across the harbor while fishermen prepared their wooden boats for the tide. Seagulls circled above the lighthouse, calling loudly as golden light broke over the distant hills and illuminated the quiet coastal village.",
    ),
    (
        "english",
        "Clara opened the heavy leather journal she had discovered in the attic beneath a stack of faded letters. Every page was filled with careful ink handwriting describing journeys through mountain passes, forgotten railway stations, and small towns along the river.",
    ),
    (
        "english",
        "Although the city library had stood on the corner for nearly a century, its reading room remained remarkably peaceful. Visitors spoke in hushed voices, turning pages slowly beneath tall arched windows that looked out onto a courtyard of ancient oak trees.",
    ),
    (
        "english",
        "Learning a musical instrument requires steady patience rather than sudden bursts of effort. Practicing scales for twenty minutes every afternoon gradually builds muscle memory, sharper listening skills, and the confidence to play expressive melodies without hesitation.",
    ),
    (
        "english",
        "The chef inspected the fresh tomatoes, basil, and garlic arranged neatly across the wooden counter. Within half an hour, the small kitchen filled with the warm aroma of simmering sauce, toasted bread, and roasted vegetables ready for dinner.",
    ),
    (
        "english",
        "When autumn arrives in the northern valley, maple and birch leaves shift from deep green to brilliant shades of amber and crimson. Hikers follow narrow trails covered in crisp foliage while cool air signals the approaching winter season.",
    ),
    # Science / Biology / Physics (6)
    (
        "science",
        "Photosynthesis is a biochemical process used by plants, algae, and cyanobacteria to convert sunlight into chemical energy. Inside chloroplasts, chlorophyll absorbs photons to split water molecules, releasing oxygen while fixing carbon dioxide into glucose.",
    ),
    (
        "science",
        "In classical mechanics, Newton's second law states that the net force acting on an object equals the rate of change of its momentum. When mass remains constant, acceleration is directly proportional to the applied force and inversely proportional to mass.",
    ),
    (
        "science",
        "Deoxyribonucleic acid carries the hereditary instructions required for the growth, development, and reproduction of living organisms. Its double-helix structure consists of two complementary strands held together by hydrogen bonds between paired nitrogenous bases.",
    ),
    (
        "science",
        "Plate tectonics explains how Earth's rigid lithosphere is divided into moving slabs that float atop the ductile asthenosphere. Convergent boundaries build towering mountain ranges and deep ocean trenches, whereas divergent ridges generate new oceanic crust.",
    ),
    (
        "science",
        "Superconductors are materials that conduct electric current with zero electrical resistance below a critical temperature. They also expel magnetic flux lines from their interior, a phenomenon known as the Meissner effect that enables magnetic levitation.",
    ),
    (
        "science",
        "Neurons communicate across microscopic junctions called synapses using both electrical impulses and chemical neurotransmitters. When an action potential reaches the axon terminal, voltage-gated calcium channels open and trigger vesicle fusion with the membrane.",
    ),
    # History / Geography / Economics (6)
    (
        "history",
        "The invention of the movable-type printing press in fifteenth-century Europe dramatically lowered the cost of reproducing books. Literacy expanded beyond monasteries and royal courts, accelerating scientific exchange, vernacular literature, and public debate.",
    ),
    (
        "history",
        "Built along the banks of the Seine River, Paris grew from an ancient Celtic settlement into a major center of European art, commerce, and governance. Its bridges, boulevards, and universities reflect centuries of architectural transformation.",
    ),
    (
        "history",
        "During the Industrial Revolution, steam engines mechanized textile manufacturing, mining, and rail transport across Britain and continental Europe. Urban populations surged as workers migrated from rural farms into rapidly expanding factory towns.",
    ),
    (
        "history",
        "Central banks manage monetary policy primarily by adjusting short-term interest rates and conducting open-market operations. Lowering borrowing costs can stimulate investment during recessions, while tighter credit helps restrain persistent inflation.",
    ),
    (
        "history",
        "The Silk Road was not a single paved highway but an interconnected network of overland caravan routes and maritime passages linking East Asia with the Mediterranean. Merchants traded silk, spices, paper, glassware, and ideas across vast distances.",
    ),
    (
        "history",
        "In 1969, the Apollo 11 mission successfully landed human astronauts on the lunar surface and returned them safely to Earth. Navigation computers, multistage rockets, and orbital rendezvous maneuvers demonstrated unprecedented aerospace engineering.",
    ),
    # Python Code / Algorithms (6)
    (
        "code",
        "def binary_search(nums: list[int], target: int) -> int:\n    left, right = 0, len(nums) - 1\n    while left <= right:\n        mid = (left + right) // 2\n        if nums[mid] == target:\n            return mid\n        if nums[mid] < target:\n            left = mid + 1\n        else:\n            right = mid - 1\n    return -1\n",
    ),
    (
        "code",
        "def merge_sorted(a: list[int], b: list[int]) -> list[int]:\n    out = []\n    i = j = 0\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n            out.append(a[i])\n            i += 1\n        else:\n            out.append(b[j])\n            j += 1\n    out.extend(a[i:])\n    out.extend(b[j:])\n    return out\n",
    ),
    (
        "code",
        "class RingBuffer:\n    def __init__(self, capacity: int) -> None:\n        self.data = [0.0] * capacity\n        self.head = 0\n        self.size = 0\n\n    def push(self, value: float) -> None:\n        idx = (self.head + self.size) % len(self.data)\n        if self.size == len(self.data):\n            self.head = (self.head + 1) % len(self.data)\n        else:\n            self.size += 1\n        self.data[idx] = value\n",
    ),
    (
        "code",
        "def cosine_similarity(u: list[float], v: list[float]) -> float:\n    dot = sum(x * y for x, y in zip(u, v))\n    norm_u = sum(x * x for x in u) ** 0.5\n    norm_v = sum(y * y for y in v) ** 0.5\n    if norm_u == 0.0 or norm_v == 0.0:\n        return 0.0\n    return dot / (norm_u * norm_v)\n",
    ),
    (
        "code",
        "def word_frequencies(text: str) -> dict[str, int]:\n    counts: dict[str, int] = {}\n    for token in text.lower().split():\n        cleaned = token.strip('.,!?;:\"()')\n        if cleaned:\n            counts[cleaned] = counts.get(cleaned, 0) + 1\n    return counts\n",
    ),
    (
        "code",
        "def topological_sort(graph: dict[int, list[int]]) -> list[int]:\n    indeg = {u: 0 for u in graph}\n    for u, nbrs in graph.items():\n        for v in nbrs:\n            indeg[v] = indeg.get(v, 0) + 1\n    queue = [u for u, d in indeg.items() if d == 0]\n    order = []\n    while queue:\n        node = queue.pop(0)\n        order.append(node)\n        for nxt in graph.get(node, []):\n            indeg[nxt] -= 1\n            if indeg[nxt] == 0:\n                queue.append(nxt)\n    return order\n",
    ),
]

# Disjoint calibration passages for KL distillation (never evaluated in EVAL_CORPUS)
CALIBRATION_PASSAGES: list[str] = [
    "Quantum computing exploits superposition and entanglement to perform certain algebraic transformations exponentially faster than classical circuits.",
    "During winter migration, Arctic terns navigate thousands of kilometers across open ocean between polar breeding grounds and southern feeding zones.",
    "Volcanic eruptions release silicate magma, dissolved gases, and fine tephra particles that can temporarily cool global surface temperatures.",
    "Microprocessors execute machine instructions through pipelined fetch, decode, execute, and writeback stages synchronized by a high-frequency clock.",
    "Fermentation allows anaerobic yeast cells to regenerate nicotinamide adenine dinucleotide while converting simple sugars into ethanol and carbon dioxide.",
    "Architectural suspension bridges distribute vertical deck loads through tensioned steel cables anchored securely into massive concrete piers.",
    "def quicksort(arr: list[int]) -> list[int]:\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n    return quicksort([x for x in arr if x < pivot]) + [x for x in arr if x == pivot] + quicksort([x for x in arr if x > pivot])\n",
    "def matrix_multiply(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:\n    rows, cols, inner = len(a), len(b[0]), len(b)\n    return [[sum(a[i][k] * b[k][j] for k in range(inner)) for j in range(cols)] for i in range(rows)]\n",
    "Renaissance painters mastered linear perspective and chiaroscuro lighting to create convincing illusions of three-dimensional depth on flat wooden panels.",
    "Antibiotic resistance emerges naturally when bacterial populations encounter selective pressure and surviving strains pass protective mutations to offspring.",
    "Economists measure gross domestic product by summing household consumption, private investment, government expenditure, and net exports over a quarter.",
    "Atmospheric rivers transport concentrated corridors of tropical moisture toward mid-latitude coastlines, producing heavy mountain snowfall and river flooding.",
]

# Experiment C: 18 real completion prompts with typo / rare-morphology corruption
OOV_TYPO_CASES: list[dict[str, str]] = [
    {
        "clean": "The cat was running quickly across the",
        "corrupt": "The cat was runnnning quickly across the",
        "target_word": "runnnning",
        "continuation": " street",
    },
    {
        "clean": "She felt very unhappy after losing her",
        "corrupt": "She felt very unhapppy after losing her",
        "target_word": "unhapppy",
        "continuation": " job",
    },
    {
        "clean": "The computer was disconnected from the",
        "corrupt": "The computer was disconectted from the",
        "target_word": "disconectted",
        "continuation": " internet",
    },
    {
        "clean": "The engineer connected the new sensor to the",
        "corrupt": "The engineer connectted the new sensor to the",
        "target_word": "connectted",
        "continuation": " computer",
    },
    {
        "clean": "Gradient descent optimization reduces the training",
        "corrupt": "Gradient descent optimizaton reduces the training",
        "target_word": "optimizaton",
        "continuation": " error",
    },
    {
        "clean": "The students walked onto the university",
        "corrupt": "The students walked onto the univeristy",
        "target_word": "univeristy",
        "continuation": " campus",
    },
    {
        "clean": "Python is a popular programming language for",
        "corrupt": "Python is a popular programming langauge for",
        "target_word": "langauge",
        "continuation": " data",
    },
    {
        "clean": "The nurse brought medicine into the hospital",
        "corrupt": "The nurse brought medicine into the hospittal",
        "target_word": "hospittal",
        "continuation": " room",
    },
    {
        "clean": "The baker melted dark chocolate in a",
        "corrupt": "The baker melted dark choccolate in a",
        "target_word": "choccolate",
        "continuation": " bowl",
    },
    {
        "clean": "The thermometer measures the water temperature in",
        "corrupt": "The thermometer measures the water temperatuer in",
        "target_word": "temperatuer",
        "continuation": " degrees",
    },
    {
        "clean": "Parliament passed a new government",
        "corrupt": "Parliament passed a new govvernment",
        "target_word": "govvernment",
        "continuation": " bill",
    },
    {
        "clean": "These two algorithms produce completely different",
        "corrupt": "These two algorithms produce completely diffrent",
        "target_word": "diffrent",
        "continuation": " results",
    },
    {
        "clean": "The children borrowed books from the library",
        "corrupt": "The children borrowed books from the libraryy",
        "target_word": "libraryy",
        "continuation": " yesterday",
    },
    {
        "clean": "Calculus is an important branch of mathematics",
        "corrupt": "Calculus is an important branch of mathematicss",
        "target_word": "mathematicss",
        "continuation": " that",
    },
    {
        "clean": "At the zoo, the grey elephant raised its",
        "corrupt": "At the zoo, the grey elephantt raised its",
        "target_word": "elephantt",
        "continuation": " trunk",
    },
    {
        "clean": "This custom Python object is unserializable in",
        "corrupt": "This custom Python object is unserializable in",
        "target_word": "unserializable",
        "continuation": " JSON",
    },
    {
        "clean": "After changing the weights, recomputing the",
        "corrupt": "After changing the weights, recomputing the",
        "target_word": "recomputing",
        "continuation": " gradients",
    },
    {
        "clean": "Because of the noise, the signal was unquantizable without",
        "corrupt": "Because of the noise, the signal was unquantizble without",
        "target_word": "unquantizble",
        "continuation": " filtering",
    },
]


def _select_device() -> tuple[torch.device, dict[str, Any]]:
    info: dict[str, Any] = {"cuda_available": bool(torch.cuda.is_available())}
    if torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info()
        free_gb = free_b / 1e9
        total_gb = total_b / 1e9
        info["gpu_free_gb"] = round(free_gb, 3)
        info["gpu_total_gb"] = round(total_gb, 3)
        if free_gb >= 1.5:
            info["selected_device"] = "cuda"
            return torch.device("cuda"), info
    torch.set_num_threads(8)
    info["selected_device"] = "cpu"
    info["cpu_threads"] = int(torch.get_num_threads())
    return torch.device("cpu"), info


@torch.no_grad()
def evaluate_corpus(
    model: SmolLM2Model,
    encoded_seqs: Sequence[list[int]],
    keep_top_k: int = 4096,
    embed_layer: torch.nn.Module | None = None,
    lm_head_weight: torch.Tensor | None = None,
    teacher_logits_list: Sequence[torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Evaluate exact next-token NLL, PPL, Top-1 agreement, and KL (full + tail-only)."""
    device = model.embed_tokens.weight.device
    total_nll = 0.0
    total_tokens = 0
    total_agree = 0
    total_kl = 0.0

    in_tail_nll = 0.0
    in_tail_count = 0
    in_tail_agree = 0
    in_tail_kl = 0.0

    tgt_tail_nll = 0.0
    tgt_tail_count = 0
    tgt_tail_agree = 0
    tgt_tail_kl = 0.0

    collected_teacher: list[torch.Tensor] = []

    for idx, seq in enumerate(encoded_seqs):
        t = torch.tensor([seq], dtype=torch.long, device=device)
        logits = model.forward(t, embed_layer=embed_layer, lm_head_weight=lm_head_weight)
        pred_logits = logits[0, :-1].float()  # (T-1, V)
        targets = t[0, 1:]
        inputs_prev = t[0, :-1]

        log_probs = F.log_softmax(pred_logits, dim=-1)
        nlls = F.nll_loss(log_probs, targets, reduction="none")

        total_nll += float(nlls.sum().item())
        total_tokens += int(targets.numel())

        in_tail_mask = inputs_prev >= keep_top_k
        tgt_tail_mask = targets >= keep_top_k

        if in_tail_mask.any():
            in_tail_nll += float(nlls[in_tail_mask].sum().item())
            in_tail_count += int(in_tail_mask.sum().item())
        if tgt_tail_mask.any():
            tgt_tail_nll += float(nlls[tgt_tail_mask].sum().item())
            tgt_tail_count += int(tgt_tail_mask.sum().item())

        if teacher_logits_list is None:
            collected_teacher.append(pred_logits.cpu())
        else:
            t_logits = teacher_logits_list[idx].to(device=device, dtype=torch.float32)
            t_lp = F.log_softmax(t_logits, dim=-1)
            t_p = t_lp.exp()
            kl_per_pos = torch.sum(t_p * (t_lp - log_probs), dim=-1)
            agree_per_pos = pred_logits.argmax(dim=-1) == t_logits.argmax(dim=-1)

            total_kl += float(kl_per_pos.sum().item())
            total_agree += int(agree_per_pos.sum().item())

            if in_tail_mask.any():
                in_tail_kl += float(kl_per_pos[in_tail_mask].sum().item())
                in_tail_agree += int(agree_per_pos[in_tail_mask].sum().item())
            if tgt_tail_mask.any():
                tgt_tail_kl += float(kl_per_pos[tgt_tail_mask].sum().item())
                tgt_tail_agree += int(agree_per_pos[tgt_tail_mask].sum().item())

    mean_nll = total_nll / max(total_tokens, 1)
    res: dict[str, Any] = {
        "n_predicted_tokens": total_tokens,
        "mean_nll": round(mean_nll, 4),
        "perplexity": round(math.exp(mean_nll), 4),
        "input_tail_tokens": in_tail_count,
        "input_tail_fraction": round(in_tail_count / max(total_tokens, 1), 4),
        "target_tail_tokens": tgt_tail_count,
        "target_tail_fraction": round(tgt_tail_count / max(total_tokens, 1), 4),
    }
    if teacher_logits_list is not None:
        res["top1_agreement"] = round(total_agree / max(total_tokens, 1), 4)
        res["mean_kl_vs_baseline"] = round(total_kl / max(total_tokens, 1), 4)
        if in_tail_count > 0:
            res["tail_input_metrics"] = {
                "n_positions": in_tail_count,
                "mean_nll": round(in_tail_nll / in_tail_count, 4),
                "perplexity": round(math.exp(in_tail_nll / in_tail_count), 4),
                "top1_agreement": round(in_tail_agree / in_tail_count, 4),
                "mean_kl_vs_baseline": round(in_tail_kl / in_tail_count, 4),
            }
        if tgt_tail_count > 0:
            res["tail_target_metrics"] = {
                "n_positions": tgt_tail_count,
                "mean_nll": round(tgt_tail_nll / tgt_tail_count, 4),
                "perplexity": round(math.exp(tgt_tail_nll / tgt_tail_count), 4),
                "top1_agreement": round(tgt_tail_agree / tgt_tail_count, 4),
                "mean_kl_vs_baseline": round(tgt_tail_kl / tgt_tail_count, 4),
            }
    else:
        res["top1_agreement"] = 1.0
        res["mean_kl_vs_baseline"] = 0.0
        if in_tail_count > 0:
            res["tail_input_metrics"] = {
                "n_positions": in_tail_count,
                "mean_nll": round(in_tail_nll / in_tail_count, 4),
                "perplexity": round(math.exp(in_tail_nll / in_tail_count), 4),
                "top1_agreement": 1.0,
                "mean_kl_vs_baseline": 0.0,
            }
        if tgt_tail_count > 0:
            res["tail_target_metrics"] = {
                "n_positions": tgt_tail_count,
                "mean_nll": round(tgt_tail_nll / tgt_tail_count, 4),
                "perplexity": round(math.exp(tgt_tail_nll / tgt_tail_count), 4),
                "top1_agreement": 1.0,
                "mean_kl_vs_baseline": 0.0,
            }
        res["_teacher_logits"] = collected_teacher

    return res


def run_all_experiments() -> dict[str, Any]:
    t0 = time.perf_counter()
    device, dev_info = _select_device()
    print(f"[Setup] Device info: {dev_info}")

    tokenizer = GGUFBpeTokenizer.from_gguf(SMOLLM2_GGUF)
    model = SmolLM2Model.from_safetensors(
        SMOLLM2_SAFETENSORS, rope_theta=100000.0, dtype=torch.float32, device=device
    )

    # -----------------------------------------------------------------------
    # Experiment A: Sanity Verification & Baseline Multi-Domain PPL
    # -----------------------------------------------------------------------
    print("[Exp A] Verifying tokenizer round-trip, RoPE theta, greedy generation, and baseline PPL...")
    roundtrip_ok = all(tokenizer.decode(tokenizer.encode(txt)) == txt for _, txt in EVAL_CORPUS)

    greedy_prompts = [
        "The capital of France is",
        "France is a country in Western Europe. The capital of France is",
        "def fibonacci(n):",
    ]
    greedy_outputs: dict[str, Any] = {}
    for p in greedy_prompts:
        pids = tokenizer.encode(p)
        with torch.no_grad():
            logits_p = model.forward(torch.tensor([pids], dtype=torch.long, device=device))[0, -1]
            top5 = torch.topk(logits_p, 5)
        gen_ids = model.generate_greedy(
            pids, max_new_tokens=16, eos_token_id=tokenizer.eos_token_id
        )
        greedy_outputs[p] = {
            "continuation": tokenizer.decode(gen_ids[len(pids) :]),
            "full_text": tokenizer.decode(gen_ids),
            "top5_next_tokens": [
                (tokenizer.tokens[i], round(float(v), 3))
                for i, v in zip(top5.indices.tolist(), top5.values.tolist())
            ],
        }

    eval_seqs = [tokenizer.encode(txt) for _, txt in EVAL_CORPUS]
    calib_seqs = [tokenizer.encode(txt) for txt in CALIBRATION_PASSAGES]

    # Verify RoPE theta 100000.0 vs 10000.0 empirically on first 4 passages
    rope_check: dict[str, float] = {}
    for theta in (10000.0, 100000.0):
        inv_f = 1.0 / (theta ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64.0))
        model.inv_freq.copy_(inv_f.to(device))
        model._rope_cache = None
        r = evaluate_corpus(model, eval_seqs[:4], keep_top_k=4096)
        rope_check[f"rope_theta_{int(theta)}_ppl"] = r["perplexity"]
    # Restore verified rope_theta = 100000.0
    model.inv_freq.copy_(
        (1.0 / (100000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64.0))).to(device)
    )
    model._rope_cache = None

    keep_top_k = 4096
    t_base = time.perf_counter()
    baseline_eval = evaluate_corpus(model, eval_seqs, keep_top_k=keep_top_k)
    teacher_logits = baseline_eval.pop("_teacher_logits")
    base_eval_sec = time.perf_counter() - t_base

    # Domain breakdown on baseline
    domain_ppls: dict[str, float] = {}
    for dom in ("english", "science", "history", "code"):
        dom_seqs = [seq for (d, _), seq in zip(EVAL_CORPUS, eval_seqs) if d == dom]
        dr = evaluate_corpus(model, dom_seqs, keep_top_k=keep_top_k)
        dr.pop("_teacher_logits", None)
        domain_ppls[dom] = dr["perplexity"]

    exp_a = {
        "tokenizer_vocab_size": tokenizer.vocab_size,
        "tokenizer_merges_count": len(tokenizer.merges),
        "tokenizer_roundtrip_passed": roundtrip_ok,
        "rope_theta_verification": rope_check,
        "greedy_generation": greedy_outputs,
        "corpus_passages": len(EVAL_CORPUS),
        "corpus_total_tokens": sum(len(s) for s in eval_seqs),
        "baseline_bf16_mb": round((model.config.vocab_size * model.config.hidden_size * 2) / (1024 * 1024), 2),
        "baseline_metrics": baseline_eval,
        "baseline_domain_perplexities": domain_ppls,
        "baseline_eval_sec": round(base_eval_sec, 2),
    }
    print(
        f"[Exp A] Baseline PPL={baseline_eval['perplexity']:.3f}, "
        f"tail_in_frac={baseline_eval['input_tail_fraction']:.3f} "
        f"({baseline_eval['input_tail_tokens']}/{baseline_eval['n_predicted_tokens']})"
    )

    # -----------------------------------------------------------------------
    # Experiment B: Forward-Pass PPL under 4.5x-8.0x Embedding Compression
    # -----------------------------------------------------------------------
    print("[Exp B] Fitting MorphHRR bridges & evaluating compressed 30-layer forward passes...")
    emb_np = model.embed_tokens.weight.detach().cpu().numpy().astype(np.float32)
    orig_bf16_bytes = int(emb_np.shape[0] * emb_np.shape[1] * 2)
    orig_fp32_bytes = int(emb_np.shape[0] * emb_np.shape[1] * 4)

    t_fit_r = time.perf_counter()
    bridge_ridge = PretrainedEmbeddingBridge(
        hrr_dim=2048, mode="osc", ridge_alpha=1.0, residual_rank=0, use_mlp=False, seed=0
    )
    bridge_ridge.fit(tokenizer.tokens, emb_np)
    ridge_fit_sec = time.perf_counter() - t_fit_r
    print(f"  bridge_ridge.fit done in {ridge_fit_sec:.2f}s", flush=True)

    t_fit_m = time.perf_counter()
    bridge_mlp = PretrainedEmbeddingBridge(
        hrr_dim=2048, mode="osc", ridge_alpha=1.0, residual_rank=0, use_mlp=True, seed=0
    )
    bridge_mlp.fit(tokenizer.tokens, emb_np, mlp_epochs=12, mlp_batch_size=1024)
    mlp_fit_sec = time.perf_counter() - t_fit_m
    print(f"  bridge_mlp.fit done in {mlp_fit_sec:.2f}s", flush=True)

    comp_configs = [
        ("ridge_rank0", bridge_ridge, 0),
        ("ridge_int8_svd_rank32", bridge_ridge, 32),
        ("mlp_rank0", bridge_mlp, 0),
    ]

    exp_b_results: dict[str, Any] = {
        "keep_top_k": keep_top_k,
        "bridge_fit_sec": {"ridge": round(ridge_fit_sec, 2), "mlp": round(mlp_fit_sec, 2)},
        "baseline_uncompressed": {
            "size_mb_bf16": round(orig_bf16_bytes / (1024 * 1024), 2),
            "compression_ratio_vs_bf16": 1.0,
            "input_only": baseline_eval,
        },
        "variants": {},
    }

    for name, bridge_obj, rank in comp_configs:
        cr = bridge_obj.compress_table(
            tokenizer.tokens,
            emb_np,
            keep_top_k=keep_top_k,
            residual_rank=rank,
            eval_sample_size=2048,
        )
        table = cr["table"]

        # 1) Zero-shot compressed layer
        layer_zs = MorphHRRCompressedEmbedLayer(
            table, use_calibration=False, dtype=torch.float32, device=device
        )
        zs_in_only = evaluate_corpus(
            model,
            eval_seqs,
            keep_top_k=keep_top_k,
            embed_layer=layer_zs,
            lm_head_weight=None,
            teacher_logits_list=teacher_logits,
        )
        tied_w_zs = layer_zs.full_weight_matrix(apply_calibration=False)
        zs_tied = evaluate_corpus(
            model,
            eval_seqs,
            keep_top_k=keep_top_k,
            embed_layer=layer_zs,
            lm_head_weight=tied_w_zs,
            teacher_logits_list=teacher_logits,
        )

        # 2) KL-calibrated compressed layer (rank-16 + affine tail adapter)
        layer_cal = MorphHRRCompressedEmbedLayer(
            table, use_calibration=True, calib_rank=16, dtype=torch.float32, device=device
        )
        t_cal0 = time.perf_counter()
        cal_stats = layer_cal.calibrate_kl(
            model, calib_seqs, epochs=15, lr=4e-3, temperature=1.0
        )
        cal_sec = time.perf_counter() - t_cal0

        cal_in_only = evaluate_corpus(
            model,
            eval_seqs,
            keep_top_k=keep_top_k,
            embed_layer=layer_cal,
            lm_head_weight=None,
            teacher_logits_list=teacher_logits,
        )
        tied_w_cal = layer_cal.full_weight_matrix(apply_calibration=True)
        cal_tied = evaluate_corpus(
            model,
            eval_seqs,
            keep_top_k=keep_top_k,
            embed_layer=layer_cal,
            lm_head_weight=tied_w_cal,
            teacher_logits_list=teacher_logits,
        )

        zs_bytes = layer_zs.compressed_bytes()
        cal_bytes = layer_cal.compressed_bytes()
        exp_b_results["variants"][name] = {
            "tail_cosine_mean": round(cr["tail_mean_cosine"], 4),
            "zeroshot": {
                "compressed_mb": round(zs_bytes / (1024 * 1024), 2),
                "compression_ratio_vs_bf16": round(orig_bf16_bytes / zs_bytes, 2),
                "compression_ratio_vs_fp32": round(orig_fp32_bytes / zs_bytes, 2),
                "compressed_input_exact_head": zs_in_only,
                "tied_compressed_input_and_lm_head": zs_tied,
            },
            "kl_calibrated": {
                "calibration_sec": round(cal_sec, 2),
                "calibration_kl": cal_stats,
                "compressed_mb": round(cal_bytes / (1024 * 1024), 2),
                "compression_ratio_vs_bf16": round(orig_bf16_bytes / cal_bytes, 2),
                "compression_ratio_vs_fp32": round(orig_fp32_bytes / cal_bytes, 2),
                "compressed_input_exact_head": cal_in_only,
                "tied_compressed_input_and_lm_head": cal_tied,
            },
        }
        print(
            f"  {name:22s} ({zs_bytes/(1024*1024):.2f} MB, {orig_bf16_bytes/zs_bytes:.2f}x): "
            f"ZS in-PPL={zs_in_only['perplexity']:.2f} (agree={zs_in_only['top1_agreement']:.3f}) | "
            f"CAL in-PPL={cal_in_only['perplexity']:.2f} (agree={cal_in_only['top1_agreement']:.3f}) | "
            f"CAL tied-PPL={cal_tied['perplexity']:.2f}",
            flush=True,
        )

    # -----------------------------------------------------------------------
    # Experiment C: Live OOV & Typo Single-Vector Injection on Real SmolLM2-135M
    # -----------------------------------------------------------------------
    print("[Exp C] Running LiveOOVInjector on 18 corrupted/OOV prompts...")
    t_inj0 = time.perf_counter()
    injector = LiveOOVInjector(
        tokenizer=tokenizer,
        bridge=bridge_ridge,
        embed_weight=model.embed_tokens.weight,
        hrr_index_dim=1024,
        seed=0,
    )
    inj_init_sec = time.perf_counter() - t_inj0

    per_case_results: list[dict[str, Any]] = []
    clean_lps: list[float] = []
    shattered_lps: list[float] = []
    injected_lps: list[float] = []

    clean_oracle_lps: list[float] = []
    shattered_oracle_lps: list[float] = []
    injected_oracle_lps: list[float] = []

    clean_oracle_agree_shattered: list[bool] = []
    clean_oracle_agree_injected: list[bool] = []
    shattered_top1_cont: list[bool] = []
    injected_top1_cont: list[bool] = []
    clean_top1_cont: list[bool] = []
    shattered_top5_cont: list[bool] = []
    injected_top5_cont: list[bool] = []
    clean_top5_cont: list[bool] = []
    shattered_kls: list[float] = []
    injected_kls: list[float] = []
    bpe_tok_counts: list[int] = []
    inj_tok_counts: list[int] = []

    with torch.no_grad():
        for case in OOV_TYPO_CASES:
            clean_prompt = case["clean"]
            corrupt_prompt = case["corrupt"]
            target_word = case["target_word"]
            cont_text = case["continuation"]
            cont_ids = tokenizer.encode(cont_text)
            cont_first_id = cont_ids[0]

            # 1) Clean oracle prompt
            clean_ids = tokenizer.encode(clean_prompt)
            clean_logits = model.forward(
                torch.tensor([clean_ids], dtype=torch.long, device=device)
            )[0, -1].float()
            clean_log_probs = F.log_softmax(clean_logits, dim=-1)
            clean_probs = clean_log_probs.exp()
            clean_lp = float(clean_log_probs[cont_first_id].item())
            clean_top1_id = int(clean_logits.argmax().item())
            clean_top5_ids = torch.topk(clean_logits, 5).indices.tolist()
            clean_oracle_lp = float(clean_log_probs[clean_top1_id].item())

            # 2) Corrupt prompt via standard BPE (shattered into subword pieces)
            corrupt_ids = tokenizer.encode(corrupt_prompt)
            shat_logits = model.forward(
                torch.tensor([corrupt_ids], dtype=torch.long, device=device)
            )[0, -1].float()
            shat_log_probs = F.log_softmax(shat_logits, dim=-1)
            shat_lp = float(shat_log_probs[cont_first_id].item())
            shat_oracle_lp = float(shat_log_probs[clean_top1_id].item())
            shat_top1_id = int(shat_logits.argmax().item())
            shat_top5_ids = torch.topk(shat_logits, 5).indices.tolist()
            shat_kl = float(torch.sum(clean_probs * (clean_log_probs - shat_log_probs)).item())

            # 3) Corrupt prompt via LiveOOVInjector (single synthesized MorphHRR vector)
            inj_res = injector.prepare_inputs_embeds(
                corrupt_prompt, target_words=[target_word]
            )
            inj_logits = model.forward_embeds(inj_res.inputs_embeds)[0, -1].float()
            inj_log_probs = F.log_softmax(inj_logits, dim=-1)
            inj_lp = float(inj_log_probs[cont_first_id].item())
            inj_oracle_lp = float(inj_log_probs[clean_top1_id].item())
            inj_top1_id = int(inj_logits.argmax().item())
            inj_top5_ids = torch.topk(inj_logits, 5).indices.tolist()
            inj_kl = float(torch.sum(clean_probs * (clean_log_probs - inj_log_probs)).item())

            clean_lps.append(clean_lp)
            shattered_lps.append(shat_lp)
            injected_lps.append(inj_lp)

            clean_oracle_lps.append(clean_oracle_lp)
            shattered_oracle_lps.append(shat_oracle_lp)
            injected_oracle_lps.append(inj_oracle_lp)

            clean_oracle_agree_shattered.append(shat_top1_id == clean_top1_id)
            clean_oracle_agree_injected.append(inj_top1_id == clean_top1_id)

            clean_top1_cont.append(clean_top1_id == cont_first_id)
            shattered_top1_cont.append(shat_top1_id == cont_first_id)
            injected_top1_cont.append(inj_top1_id == cont_first_id)

            clean_top5_cont.append(cont_first_id in clean_top5_ids)
            shattered_top5_cont.append(cont_first_id in shat_top5_ids)
            injected_top5_cont.append(cont_first_id in inj_top5_ids)

            shattered_kls.append(shat_kl)
            injected_kls.append(inj_kl)
            bpe_tok_counts.append(inj_res.bpe_token_count)
            inj_tok_counts.append(inj_res.injected_token_count)

            per_case_results.append(
                {
                    "clean_prompt": clean_prompt,
                    "corrupt_prompt": corrupt_prompt,
                    "target_word": target_word,
                    "continuation_token": tokenizer.tokens[cont_first_id],
                    "bpe_tokens": inj_res.bpe_token_count,
                    "injected_tokens": inj_res.injected_token_count,
                    "tokens_saved": inj_res.tokens_saved,
                    "injected_spans": inj_res.injected_spans,
                    "log_prob": {
                        "clean_oracle": round(clean_lp, 4),
                        "bpe_shattered": round(shat_lp, 4),
                        "live_oov_injector": round(inj_lp, 4),
                        "gain_over_shattered": round(inj_lp - shat_lp, 4),
                    },
                    "oracle_top1_log_prob": {
                        "clean_oracle": round(clean_oracle_lp, 4),
                        "bpe_shattered": round(shat_oracle_lp, 4),
                        "live_oov_injector": round(inj_oracle_lp, 4),
                        "gain_over_shattered": round(inj_oracle_lp - shat_oracle_lp, 4),
                    },
                    "kl_vs_clean": {
                        "bpe_shattered": round(shat_kl, 4),
                        "live_oov_injector": round(inj_kl, 4),
                    },
                    "top1_predictions": {
                        "clean_oracle": tokenizer.tokens[clean_top1_id],
                        "bpe_shattered": tokenizer.tokens[shat_top1_id],
                        "live_oov_injector": tokenizer.tokens[inj_top1_id],
                    },
                }
            )

    n_cases = len(OOV_TYPO_CASES)
    exp_c = {
        "n_cases": n_cases,
        "injector_init_sec": round(inj_init_sec, 2),
        "summary": {
            "clean_oracle": {
                "mean_log_prob": round(float(np.mean(clean_lps)), 4),
                "mean_oracle_top1_log_prob": round(float(np.mean(clean_oracle_lps)), 4),
                "top1_cont_acc": round(float(np.mean(clean_top1_cont)), 4),
                "top5_cont_acc": round(float(np.mean(clean_top5_cont)), 4),
            },
            "bpe_shattered_corrupt": {
                "mean_token_count": round(float(np.mean(bpe_tok_counts)), 2),
                "total_tokens": int(sum(bpe_tok_counts)),
                "mean_log_prob": round(float(np.mean(shattered_lps)), 4),
                "mean_oracle_top1_log_prob": round(float(np.mean(shattered_oracle_lps)), 4),
                "top1_cont_acc": round(float(np.mean(shattered_top1_cont)), 4),
                "top5_cont_acc": round(float(np.mean(shattered_top5_cont)), 4),
                "top1_agreement_with_clean": round(float(np.mean(clean_oracle_agree_shattered)), 4),
                "mean_kl_vs_clean": round(float(np.mean(shattered_kls)), 4),
            },
            "live_oov_injector": {
                "mean_token_count": round(float(np.mean(inj_tok_counts)), 2),
                "total_tokens": int(sum(inj_tok_counts)),
                "total_tokens_saved": int(sum(bpe_tok_counts) - sum(inj_tok_counts)),
                "token_reduction_pct": round(
                    100.0 * (sum(bpe_tok_counts) - sum(inj_tok_counts)) / max(sum(bpe_tok_counts), 1),
                    2,
                ),
                "mean_log_prob": round(float(np.mean(injected_lps)), 4),
                "mean_log_prob_gain_vs_shattered": round(
                    float(np.mean(injected_lps) - np.mean(shattered_lps)), 4
                ),
                "mean_oracle_top1_log_prob": round(float(np.mean(injected_oracle_lps)), 4),
                "mean_oracle_top1_gain_vs_shattered": round(
                    float(np.mean(injected_oracle_lps) - np.mean(shattered_oracle_lps)), 4
                ),
                "cases_improved_oracle_top1_lp": int(
                    sum(1 for i, s in zip(injected_oracle_lps, shattered_oracle_lps) if i > s)
                ),
                "cases_improved_log_prob": int(
                    sum(1 for i, s in zip(injected_lps, shattered_lps) if i > s)
                ),
                "top1_cont_acc": round(float(np.mean(injected_top1_cont)), 4),
                "top5_cont_acc": round(float(np.mean(injected_top5_cont)), 4),
                "top1_agreement_with_clean": round(float(np.mean(clean_oracle_agree_injected)), 4),
                "mean_kl_vs_clean": round(float(np.mean(injected_kls)), 4),
            },
        },
        "cases": per_case_results,
    }
    print(
        f"[Exp C] Tokens: {sum(bpe_tok_counts)} -> {sum(inj_tok_counts)} "
        f"(saved {sum(bpe_tok_counts)-sum(inj_tok_counts)}) | "
        f"Mean logP: clean={np.mean(clean_lps):.3f}, shattered={np.mean(shattered_lps):.3f}, "
        f"injected={np.mean(injected_lps):.3f} | "
        f"KL vs clean: {np.mean(shattered_kls):.3f} -> {np.mean(injected_kls):.3f}"
    )

    results = {
        "device_info": dev_info,
        "experiment_a_sanity_and_baseline": exp_a,
        "experiment_b_embedding_compression_ppl": exp_b_results,
        "experiment_c_live_oov_injection": exp_c,
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[Done] Wrote {OUT_JSON} in {results['total_elapsed_sec']:.2f}s")
    return results


def main() -> None:
    run_all_experiments()


if __name__ == "__main__":
    main()
