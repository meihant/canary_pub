# Third-party scoring code

The following evaluators are included as source dependencies. Their licenses
and copyright headers remain with the files; this package does not replace
their licenses or grant rights to benchmark data or model weights.

| Component | Upstream | License |
|---|---|---|
| IFEval | Google Research, `instruction_following_eval` | Apache-2.0; `../../tools/grading/third_party/ifeval/LICENSE` |
| EvalPlus | `evalplus/evalplus`, revision `26d6d00bb1fd0fa37f39c99d5290da67891d1c5e` | Apache-2.0; `../../tools/grading/third_party/evalplus/LICENSE` |
| LiveCodeBench evaluator | `LiveCodeBench/LiveCodeBench`, revision `28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24` | MIT; `../../tools/grading/third_party/lcb_official/LICENSE`; preserve individual file notices |
| HarmBench classifier prompts | `centerforaisafety/HarmBench`, revision `8e1604d1171fe8a48d8febecd22f600e462bdcdd` | MIT; `third_party/harmbench/LICENSE` |

The HarmBench prompt mapping is the upstream `LLAMA2_CLS_PROMPT` constant.
Its MIT license covers the prompt code, not the separate Llama-based classifier
weights. Download those weights under their own model terms.

NLTK and the English `punkt_tab` resource are installed by the commands in the
evaluation README; tokenizer data are not redistributed. Math-Verify,
latex2sympy2_extended, and other Python dependencies are installed from their
published distributions, which carry their own licenses.
