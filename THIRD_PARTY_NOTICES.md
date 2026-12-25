# Third-party notices

| Part | Source | Licence |
| --- | --- | --- |
| Prompt templates and training setup (`lora_ranks/data.py`, `lora_ranks/train.py`) | [tloen/alpaca-lora](https://github.com/tloen/alpaca-lora) and [AGI-Edgerunners/LLM-Adapters](https://github.com/AGI-Edgerunners/LLM-Adapters), as modified in Super-Tuning | Apache-2.0 (`LICENSES/Apache-2.0.txt`); modifications MIT (`LICENSE`) |
| Generation settings and answer parsing (`lora_ranks/score.py`) | AGI-Edgerunners/LLM-Adapters, as modified in Super-Tuning | Apache-2.0; modifications MIT |

These files were changed for this study.

**Not included, downloaded when you run the code:**

- **Data:** Math14K and six test sets, from LLM-Adapters at commit `816657208af4db747803f87ba40a4c71383fed7a`. Rights stay
  with the original dataset authors. `lora_ranks/math17k_order.json` holds only positions in those files, no text.
- **Model:** Llama 3.2 1B, under Meta's Llama 3.2 Community License.
