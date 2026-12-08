<div align="center">
<img src="gui/assets/logo.jpeg" alt="CellVoyager Logo" width="700">
</div>

# Demo
To try out the CellVoyager UI, check out the [CellVoyager demo](https://cellvoyager.org).

*Note: because of memory constraints, this uses a pre-loaded dataset + dataset summary (the one used for the COVID-19 case study).*

# Installation

Clone the repository and create the conda environment:

```bash
git clone https://github.com/zou-group/CellVoyager.git
cd CellVoyager
conda env create -f environment.yml
conda activate CellVoyager
```

CellVoyager needs credentials for the model providers you use. Put them in a `.env` file in the project root (only the ones you need):

```
ANTHROPIC_API_KEY=sk-ant-xxxxxxxxxxxxx
OPENAI_API_KEY=sk-xxxxxxxxxxxxx
```

# Models and providers

CellVoyager uses a model for several roles. Each one is set with a `provider/model` string:

| Role | CLI flag | Default |
|---|---|---|
| Hypothesis generation and critique | `--model-name` (`--base-url`) | `anthropic/claude-sonnet-5-5` |
| Code execution | `--execution-model` (`--execution-base-url`) | the hypothesis model if it can drive the execution agent, else `anthropic/claude-sonnet-5-5` |
| DeepResearch background (`--deepresearch`) | `--research-model` | the hypothesis model if it's on the OpenAI or Anthropic API, else `openai/gpt-6.2-astra` or `anthropic/claude-sonnet-5-5`, depending on which key is set |
| Progress summaries and notebook chat in the GUI | `--utility-model` | the hypothesis model |

| Provider prefix | What it talks to | Configuration |
|---|---|---|
| `anthropic/` | Claude API (Messages API), or any Anthropic-compatible server | `ANTHROPIC_API_KEY` (or `ANTHROPIC_AUTH_TOKEN`), optional `ANTHROPIC_BASE_URL` |
| `openai/` | OpenAI API (Responses API) | `OPENAI_API_KEY`, optional `OPENAI_BASE_URL` |
| `bedrock/` | Amazon Bedrock. `anthropic.claude-*` IDs use Claude in Amazon Bedrock (bedrock-mantle). Every other ID, such as the `us.`/`global.` inference profiles for Claude and Amazon Ergo, or an ARN, uses the Converse API | Standard AWS credentials (`AWS_PROFILE`, SSO, access keys, instance roles) or `AWS_BEARER_TOKEN_BEDROCK`; `AWS_REGION` |
| `ollama/` | Ollama (local or Ollama cloud models) | `OLLAMA_HOST` (default `http://localhost:11434`) |
| `moonshot/` | Moonshot / Kimi | `MOONSHOT_API_KEY` |
| `openai-compatible/` | Any OpenAI-compatible server: vLLM, LM Studio, llama.cpp, LiteLLM proxy, OpenRouter, Azure OpenAI v1, ... | `OPENAI_COMPATIBLE_BASE_URL`, optional `OPENAI_COMPATIBLE_API_KEY` |

Bare names still work: `claude-*` means `anthropic/`, `gpt-*` and `o*` mean `openai/`, `kimi-*` means `moonshot/`, and Bedrock model IDs mean `bedrock/`.

### AWS credentials for Bedrock

Bedrock calls use the standard AWS credential chain, so any of these work (set them in your shell or in `.env`):

| Method | How |
|---|---|
| Bedrock API key | `AWS_BEARER_TOKEN_BEDROCK=...` |
| Access keys in environment variables | `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`, plus `AWS_SESSION_TOKEN` for temporary session keys |
| SSO (IAM Identity Center) profile | `aws sso login --profile NAME`, then `AWS_PROFILE=NAME` |
| Profile with keys in `~/.aws/credentials` | `AWS_PROFILE=NAME`; long-term keys, or temporary keys with `aws_session_token` |
| Other profiles | assume-role (`role_arn` / `source_profile`) and `credential_process` profiles, via `AWS_PROFILE=NAME` |
| No configuration | the `default` profile, or a container or EC2 instance role |

If more than one is set, the first match in the table wins: an API key beats environment keys, and environment keys beat `AWS_PROFILE`. This order is the same for all three Bedrock paths: the Converse API, the Mantle endpoint, and the execution agent. The region comes from `AWS_REGION`, then `AWS_DEFAULT_REGION`, then the profile's `region`. `AWS_SHARED_CREDENTIALS_FILE` and `AWS_CONFIG_FILE` are honored.

Before a run starts, CellVoyager prints which credentials it will use and checks them with a free STS `GetCallerIdentity` call. An expired SSO login, expired temporary keys, revoked keys or a missing profile are reported with the fix instead of failing mid-run. API keys can only be used against Bedrock itself, so they are checked by the first model call. SSO and assumed-role credentials are refreshed automatically during long runs. Temporary keys in environment variables or `~/.aws/credentials` can't be refreshed, so make sure they outlast the run.

The execution agent (the default `claude` execution mode) runs on the Claude Agent SDK, so it needs an endpoint that speaks the Anthropic Messages API: `anthropic/...` (including an Anthropic-compatible server via `--execution-base-url`), `bedrock/<Claude model ID>`, or `ollama/<model>` (Ollama 0.14 or later). For models that only speak the OpenAI API, use `--execution-mode legacy`, which works with every provider. Its plot interpretation step sends images to the execution model; with a text-only model such as Amazon Ergo it interprets the text output instead.

The DeepResearch step uses the provider's built-in web search tool, so it needs the OpenAI or Anthropic API. On other providers it is skipped with a warning.

Structured output uses each provider's native JSON-schema mode. If an endpoint doesn't support it (some local servers), CellVoyager asks for JSON in the prompt, validates it, and retries.

Optional environment settings: `CELLVOYAGER_MAX_OUTPUT_TOKENS` (default 16000 for Claude models), `CELLVOYAGER_REASONING_EFFORT` (e.g. `low`, `medium`, `high`), `CELLVOYAGER_LLM_TIMEOUT` (seconds, default 600). On the Claude API, refusal fallbacks are on for Opus 5.5, Sonnet 5.5 and the Fable 5.1/5.2 models: the API retries a declined request on a fallback model. Set `CELLVOYAGER_ANTHROPIC_FALLBACKS=0` to turn this off.

## Examples

Anthropic API (the default):

```bash
python run_cellvoyager.py --h5ad-path data.h5ad --paper-path summary.txt
```

Amazon Bedrock, using Claude for everything (a `us.` cross-region inference profile; `anthropic.claude-sonnet-5-5` would use the Mantle endpoint instead, where your account has access to it):

```bash
export AWS_PROFILE=my-bedrock-profile AWS_REGION=us-west-2
python run_cellvoyager.py --model-name bedrock/us.anthropic.claude-sonnet-5-5 --h5ad-path data.h5ad --paper-path summary.txt
```

Amazon Ergo on Bedrock for hypotheses. Ergo has no Anthropic Messages API, so it can't run the Claude execution agent; execution defaults to Claude Sonnet 5.5 on Bedrock with the same region prefix (`us.` here):

```bash
python run_cellvoyager.py --model-name bedrock/us.amazon.ergo-1.0 --h5ad-path data.h5ad --paper-path summary.txt
```

Ergo for everything, using the legacy executor. Ergo takes text only, so results are interpreted from text output rather than plots:

```bash
python run_cellvoyager.py --execution-mode legacy --model-name bedrock/us.amazon.ergo-1.0 \
    --h5ad-path data.h5ad --paper-path summary.txt
```

Ergo is called only through its inference profiles: `us.amazon.ergo-1.0` keeps requests in US regions, and `global.amazon.ergo-1.0` can route to any commercial region. Ergo always reasons; set `CELLVOYAGER_REASONING_EFFORT` (`low` to `max`) to control how much.

Bedrock serves each model on its own set of endpoints, and model access varies by account and region. If an `anthropic.` (Mantle) ID returns "model does not exist", try the model's `us.`/`global.` inference profile ID, which goes through the Converse API (`aws bedrock list-inference-profiles` lists them).

Ollama (local models or Ollama cloud models), for both roles:

```bash
python run_cellvoyager.py --model-name ollama/qwen3-coder --h5ad-path data.h5ad --paper-path summary.txt
```

vLLM, LM Studio, or a company gateway that speaks the OpenAI API, with the legacy executor:

```bash
python run_cellvoyager.py --execution-mode legacy \
    --model-name openai-compatible/Qwen/Qwen3-32B --base-url http://localhost:8000/v1 \
    --h5ad-path data.h5ad --paper-path summary.txt
```

An Anthropic-compatible gateway for the execution agent:

```bash
python run_cellvoyager.py --execution-model anthropic/claude-sonnet-5-5 \
    --execution-base-url https://llm-gateway.example.com --h5ad-path data.h5ad --paper-path summary.txt
```

# Usage

## GUI (Recommended)

```bash
streamlit run gui/app.py
```

This opens a browser-based interface where you can upload datasets, configure settings, and monitor analyses in real time. 

It also simulatenously builds a Jupyter notebook in your `outputs/` folder.

### GUI Home Screen

<img width="1881" height="906" alt="image" src="https://github.com/user-attachments/assets/bb78208d-fe36-4b5b-a8f1-4f9eff1fb34e" />


| Input | Description |
|---|---|
| Dataset | Drag and drop a .h5ad AnnData file from your computer |
| Dataset Summary | A summary for the dataset you are inputting (e.g. which diseases, tissues, etc. are in the dataset) |
| Past Analyses Tried | Any analyses that you've already conducted and want the agent to build on top of |
| Directions to Focus On | Guides the agent on which general topics you want to explor (e.g. IL-17 pathway genes) |
| Additional Biological Background | Any biological background you think would benefit the agent |
| Analysis Name | The name under which your analysis will be saved in the `outputs/` folder |
| Analyses | How many analyses you want the agent to conduct |
| Max steps per analysis | Maximum number of steps for each analysis (can always extend during the analysis if needed) |
| Interactive mode | Pauses at every N steps (specified below the checkbox) for user feedback; recommended to have on |
| Notify | Plays a notification sound when the agent is ready for user feedback |
| DeepResearch | Runs a web-search research step (OpenAI or Anthropic API) for extra biological background before idea generation |
| Hypothesis generation model | Model for hypothesis generation and critique. Pick a preset or enter any `provider/model` string (see [Models and providers](#models-and-providers)) |
| Execution model | Model that runs the analysis in the notebook. "Same as hypothesis model" by default; needs an Anthropic-compatible endpoint (`anthropic/`, `bedrock/` Claude, `ollama/`) |
| Endpoints and extra models | Optional base URLs for the hypothesis and execution models, and the DeepResearch model |

### GUI Interactive Screen

<img width="2982" height="1422" alt="image" src="https://github.com/user-attachments/assets/ece22db1-dcb9-4779-a5ac-51b0301afb51" />


| Input | Description |
|---|---|
| Feedback for the agent | Any feedback you want to give the agent for its next N steps |
| Continue Analysis | Continues the analysis with any provided feedback |
| Edit Analysis | Lets you edit, insert, and run code cells. Ideal for manually extending/exploring an agent's analysis |
| Finish Analysis | Instructs the agent to wrap up the analysis and summarize its findings |
| Chat with Agent | Live chatbox (one for each analysis) with the agent |


## Terminal

```bash
python run_cellvoyager.py --h5ad-path PATH_TO_H5AD_DATASET \
                          --paper-path PATH_TO_PAPER_SUMMARY \
                          --analysis-name RUN_NAME
```

| Argument | Description |
|---|---|
| `--h5ad-path` | Path to the anndata `.h5ad` file |
| `--paper-path` | Path to a `.txt` file containing a summary of the paper / biological context |
| `--analysis-name` | Name for the analysis output directory |
| `--execution-mode` | `claude` (default) or `legacy` |
| `--model-name` | Hypothesis-generation model as `provider/model` (default: `anthropic/claude-sonnet-5-5`) |
| `--execution-model` | Execution model (default: the hypothesis model when it qualifies) |
| `--base-url`, `--execution-base-url` | Endpoint overrides for the hypothesis and execution models |
| `--research-model`, `--utility-model` | Models for DeepResearch and for GUI summaries/chat |
| `--num-analyses` | Number of analyses to run (default: 1) |
| `--max-iterations` | Max iterations per analysis (default: 8) |
| `--interactive` | Pause after each step so you can edit the notebook in Jupyter |

Run `python run_cellvoyager.py --help` for the full list of options.

The agent will work in a live Jupyter notebook and the user can interact with the agent via the terminal (if `--interactive` is enabled).

# Example

We use the COVID-19 case study from [Wilk et al. 2020](https://www.nature.com/articles/s41591-020-0944-y).

Download the `.h5ad` object:

```bash
curl -o example/covid19.h5ad "https://hosted-matrices-prod.s3-us-west-2.amazonaws.com/Single_cell_atlas_of_peripheral_immune_response_to_SARS_CoV_2_infection-25/Single_cell_atlas_of_peripheral_immune_response_to_SARS_CoV_2_infection.h5ad"
```

Then either run the GUI and drag the dataset into it or run it with `python run_cellvoyager.py`

# CellBench

To run base LLMs (gpt-4o, o3-mini) 3x on CellBench:

```
cd CellBench
python run_base_llm.py
python run_llm_judge.py
```

To run agent 3x on CellBench:

```
cd CellBench
python run_agent.py {gpt-4o|o3-mini}
```

Metrics should be printed to stdout and saved in the `responses` and `judged` dirs.
