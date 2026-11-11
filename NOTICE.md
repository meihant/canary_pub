# Attribution and scope

Canary is a private research repository for a token router between
Qwen3-0.6B and Qwen3-8B. Its three feature families follow the R2R approach.
The released router was trained separately on Bespoke-Stratos-35k and is
not an official R2R checkpoint.

- R2R: https://github.com/thu-nics/R2R
- R2R paper: https://arxiv.org/abs/2505.21600
- Training corpus: https://huggingface.co/datasets/bespokelabs/Bespoke-Stratos-35k
- Small model: https://huggingface.co/Qwen/Qwen3-0.6B
- Large model: https://huggingface.co/Qwen/Qwen3-8B

Third-party source files retain their original notices and accompanying
licenses. Model weights, datasets, and evaluation assets remain subject to
their respective upstream terms. The private repository does not replace
those terms or grant a new blanket license over third-party material.

The README follows the broad organization of the R2R project, with original
descriptions and commands for this implementation. Upstream speedup claims,
serving interfaces, and model results are not claims about Canary.
