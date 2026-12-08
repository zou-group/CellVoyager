"""
CLI entry point for CellVoyager analysis.
"""
import json
import os
import argparse
from pathlib import Path
from dotenv import load_dotenv
from cellvoyager.llm import DEFAULT_MODEL, LLMConfigError, check_credentials, describe, parse_model_spec
from cellvoyager.llm.spec import describe_aws_auth, resolve_execution_spec, resolve_research_spec

load_dotenv()


def _check_models(args, cfg=None) -> int:
    """Validate every model role's spec and credentials before any work starts.
    Returns 0 if usable, 1 after printing the problems."""
    cfg = cfg or {}
    mode = cfg.get("execution_mode", args.execution_mode)
    problems = []
    try:
        hyp = parse_model_spec(cfg.get("model_name") or args.model_name, cfg.get("base_url") or args.base_url)
        roles = {"hypothesis": hyp}
        roles["execution"] = resolve_execution_spec(
            args.execution_model or cfg.get("execution_model"),
            args.execution_base_url or cfg.get("execution_base_url"),
            hyp,
            mode,
        )
        if mode == "claude":
            from cellvoyager.llm.claude_code import claude_code_settings

            claude_code_settings(roles["execution"])
        utility = args.utility_model or cfg.get("utility_model")
        if utility:
            roles["utility"] = parse_model_spec(utility)
        if args.deepresearch or cfg.get("use_deepresearch"):
            research = resolve_research_spec(args.research_model, hyp)
            if research is None:
                print("⚠️  --deepresearch: no OpenAI or Anthropic API model available; the step will be skipped")
            else:
                roles["research"] = research
    except LLMConfigError as e:
        print(f"❌ Error: {e}")
        return 1
    for role, spec in roles.items():
        if role == "execution" and spec.provider == "anthropic" and args.anthropic_api_key:
            continue
        problem = check_credentials(spec, verify=True)
        if problem:
            problems.append(f"{role} model: {problem}")
    if problems:
        for p in problems:
            print(f"❌ Error: {p}")
        return 1
    for role, spec in roles.items():
        print(f"   {role.capitalize()} model: {describe(spec)}")
    if any(spec.provider == "bedrock" for spec in roles.values()):
        print(f"   AWS credentials: {describe_aws_auth()}")
    return 0


def main():
    parser = argparse.ArgumentParser(description="Run CellVoyager analysis agent (v2 with modular execution)")

    # REQUIRED arguments
    parser.add_argument(
        "--h5ad-path",
        default=os.path.join(os.getcwd(), "example/covid19.h5ad"),
        help="Path to the .h5ad file (default: example/covid19.h5ad)",
    )
    parser.add_argument(
        "--paper-path",
        default=os.path.join(os.getcwd(), "example/covid19_summary.txt"),
        help="Path to context summary text file (dataset summary, prior analyses, focus directions, bio background).",
    )
    parser.add_argument(
        "--analysis-name",
        default="covid19",
        help="Name for the analysis (default: covid19)",
    )

    # Execution module selection
    parser.add_argument(
        "--execution-mode",
        choices=["legacy", "claude"],
        default="claude",
        help="Execution module: 'legacy' = IdeaExecutor (programmatic kernel), "
        "'claude' = ClaudeJupyterExecutor (live Jupyter + Claude Agent SDK) (default: legacy)",
    )
    parser.add_argument(
        "--anthropic-api-key",
        default=None,
        help="Anthropic API key for the Claude execution agent (default: ANTHROPIC_API_KEY env)",
    )

    # Jupyter options (for execution_mode=claude)
    parser.add_argument(
        "--jupyter-port",
        type=int,
        default=8899,
        help="Jupyter Lab port when using claude execution (default: 8888)",
    )
    parser.add_argument(
        "--jupyter-token",
        default=None,
        help="Jupyter token (default: CELLVOYAGER or JUPYTER_TOKEN env)",
    )
    parser.add_argument(
        "--no-auto-start-jupyter",
        action="store_true",
        help="Do not auto-start Jupyter; assume it is already running",
    )
    parser.add_argument(
        "--stop-jupyter-on-complete",
        action="store_true",
        help="Stop Jupyter when analysis completes (default: keep running to inspect results)",
    )

    # Optional arguments with defaults
    parser.add_argument(
        "--model-name",
        default=DEFAULT_MODEL,
        help=(
            "Hypothesis-generation model as provider/model: openai/..., anthropic/..., "
            "bedrock/<Bedrock model ID>, ollama/..., moonshot/..., openai-compatible/... "
            f"Bare names like claude-sonnet-5-5 or gpt-5.2 also work. Default: {DEFAULT_MODEL}"
        ),
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="Endpoint override for --model-name (e.g. http://localhost:8000/v1 for vLLM, or a gateway URL)",
    )
    parser.add_argument(
        "--execution-model",
        default=None,
        help=(
            "Model for code execution. Claude mode needs an Anthropic-compatible endpoint: "
            "anthropic/<model>, bedrock/<Claude model ID>, or ollama/<model>. Legacy mode takes any "
            "provider. Defaults to --model-name when it qualifies, else " + DEFAULT_MODEL
        ),
    )
    parser.add_argument(
        "--execution-base-url",
        default=None,
        help="Endpoint override for --execution-model (e.g. an Anthropic-compatible gateway)",
    )
    parser.add_argument(
        "--research-model",
        default=None,
        help=(
            "Model for --deepresearch (needs the OpenAI or Anthropic API for web search). "
            "Defaults to the hypothesis model when it qualifies, else openai/gpt-6.2-astra or "
            "anthropic/claude-sonnet-5-5 depending on which key is set"
        ),
    )
    parser.add_argument(
        "--utility-model",
        default=None,
        help="Model for short progress summaries and notebook chat (default: --model-name)",
    )
    parser.add_argument(
        "--num-analyses",
        type=int,
        default=1,
        help="Number of analyses to run (default: 8)",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=8,
        help="Maximum iterations per analysis (default: 6)",
    )
    parser.add_argument(
        "--max-fix-attempts",
        type=int,
        default=3,
        help="Maximum fix attempts per step (default: 3)",
    )
    parser.add_argument(
        "--output-home",
        default=".",
        help="Home directory for outputs (default: current directory)",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Exact output directory (overrides output-home + timestamp). Used by GUI to track a specific run.",
    )
    parser.add_argument(
        "--log-home",
        default=".",
        help="Home directory for logs (default: current directory)",
    )
    parser.add_argument(
        "--prompt-dir",
        default=None,
        help="Directory containing prompt templates (default: built-in)",
    )

    # Boolean flags
    parser.add_argument(
        "--no-self-critique",
        action="store_true",
        help="Disable self-critique functionality",
    )
    parser.add_argument(
        "--no-vlm",
        action="store_true",
        help="Disable Vision Language Model functionality",
    )
    parser.add_argument(
        "--no-documentation",
        action="store_true",
        help="Disable documentation functionality",
    )
    parser.add_argument(
        "--log-prompts",
        action="store_true",
        help="Enable prompt logging",
    )
    parser.add_argument(
        "--deepresearch",
        action="store_true",
        help="Enable DeepResearch background generation (off by default)",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Interactive mode: agent pauses after each interpretation step. Edit the notebook in Jupyter, then press Enter and optionally type feedback for the agent.",
    )
    parser.add_argument(
        "--intervene-every",
        type=int,
        default=1,
        metavar="N",
        help="When interactive: show edit screen every N steps (default 1 = every step).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume mode: re-run a completed analysis to restore kernel state, then enter interactive mode.",
    )
    parser.add_argument(
        "--resume-output-dir",
        default=None,
        help="Output dir for resume (required when --resume).",
    )
    parser.add_argument(
        "--resume-analysis-idx",
        type=int,
        default=1,
        help="Analysis index (1-based) to resume (default 1).",
    )
    parser.add_argument(
        "--resume-intervene-every",
        type=int,
        default=None,
        help="Override intervene_every for resume (e.g. 999 to run to completion without pausing).",
    )

    args = parser.parse_args()

    openai_api_key = os.getenv("OPENAI_API_KEY")  # only used by older DeepResearch callers

    # Resume mode: handle separately before normal validation
    if args.resume:
        if not args.resume_output_dir:
            print("❌ Error: --resume-output-dir required when using --resume")
            return 1
        out_dir = Path(args.resume_output_dir)
        config_path = out_dir / ".run_config.json"
        if not config_path.exists():
            print("❌ Error: No run config found. Run config is created when starting from the GUI.")
            return 1
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        notebook_path = out_dir / f"{cfg['analysis_name']}_analysis_{args.resume_analysis_idx}.ipynb"
        if not notebook_path.exists():
            print(f"❌ Error: Notebook not found: {notebook_path}")
            return 1
        exec_mode = cfg.get("execution_mode", "claude")
        if exec_mode != "claude":
            print("❌ Error: Resume only supports execution_mode=claude")
            return 1
        cfg["use_deepresearch"] = False  # resume never re-runs the research step
        if _check_models(args, cfg):
            return 1
        intervene = args.resume_intervene_every if args.resume_intervene_every is not None else cfg.get("intervene_every", 1)
        print("🔄 Resume mode: restoring kernel state, then entering interactive mode...")
        resume_exec_kwargs = {
            "jupyter_port": args.jupyter_port,
            "jupyter_token": args.jupyter_token,
            "auto_start_jupyter": not args.no_auto_start_jupyter,
            "stop_jupyter_on_complete": args.stop_jupyter_on_complete,
            "interactive_mode": True,
            "intervene_every": intervene,
        }
        from cellvoyager.agent import AnalysisAgentV2

        agent = AnalysisAgentV2(
            h5ad_path=cfg["h5ad_path"],
            paper_summary_path=cfg["paper_path"],
            openai_api_key=openai_api_key,
            model_name=cfg.get("model_name", args.model_name),
            base_url=cfg.get("base_url") or args.base_url,
            execution_model=args.execution_model or cfg.get("execution_model"),
            execution_base_url=args.execution_base_url or cfg.get("execution_base_url"),
            utility_model=args.utility_model or cfg.get("utility_model"),
            analysis_name=cfg["analysis_name"],
            num_analyses=1,
            max_iterations=cfg.get("max_iterations", args.max_iterations),
            prompt_dir=args.prompt_dir,
            output_home=args.output_home,
            output_dir=str(out_dir),
            log_home=args.log_home,
            use_self_critique=not args.no_self_critique,
            use_VLM=not args.no_vlm,
            use_documentation=not args.no_documentation,
            log_prompts=args.log_prompts,
            max_fix_attempts=args.max_fix_attempts,
            use_deepresearch_background=False,
            execution_mode=exec_mode,
            anthropic_api_key=args.anthropic_api_key,
            **resume_exec_kwargs,
        )
        try:
            agent.run_resume(str(notebook_path), args.resume_analysis_idx - 1)
            print("\n✅ Resume session complete!")
            return 0
        except KeyboardInterrupt:
            print("\n⚠️ Resume interrupted by user")
            return 1
        except Exception as e:
            print(f"❌ Error during resume: {e}")
            return 1

    # Check if required files exist
    if not os.path.exists(args.h5ad_path):
        print(f"❌ Error: H5AD file not found: {args.h5ad_path}")
        return 1

    if not os.path.exists(args.paper_path):
        print(f"❌ Error: Paper summary file not found: {args.paper_path}")
        return 1

    print("🚀 Starting CellVoyager Analysis Agent (v2)")
    print(f"   H5AD file: {args.h5ad_path}")
    print(f"   Paper summary: {args.paper_path}")
    print(f"   Analysis name: {args.analysis_name}")
    if _check_models(args):
        return 1
    print(f"   Number of analyses: {args.num_analyses}")
    print(f"   Max iterations: {args.max_iterations}")
    print(f"   Execution mode: {args.execution_mode}")
    print(f"   Self-critique: {'❌' if args.no_self_critique else '✅'}")
    print(f"   VLM: {'❌' if args.no_vlm else '✅'}")
    print(f"   Documentation: {'❌' if args.no_documentation else '✅'}")
    if args.execution_mode == "claude":
        print(f"   Jupyter port: {args.jupyter_port}")
        print(f"   Auto-start Jupyter: {'❌' if args.no_auto_start_jupyter else '✅'}")
        print(f"   Interactive mode: {'✅' if args.interactive else '❌'}")
    print()

    # Execution kwargs for Claude mode
    execution_kwargs = {}
    if args.execution_mode == "claude":
        execution_kwargs = {
            "jupyter_port": args.jupyter_port,
            "jupyter_token": args.jupyter_token,
            "auto_start_jupyter": not args.no_auto_start_jupyter,
            "stop_jupyter_on_complete": args.stop_jupyter_on_complete,
            "interactive_mode": args.interactive,
            "intervene_every": args.intervene_every,
        }

    from cellvoyager.agent import AnalysisAgentV2

    agent = AnalysisAgentV2(
        h5ad_path=args.h5ad_path,
        paper_summary_path=args.paper_path,
        openai_api_key=openai_api_key,
        model_name=args.model_name,
        base_url=args.base_url,
        execution_model=args.execution_model,
        execution_base_url=args.execution_base_url,
        research_model=args.research_model,
        utility_model=args.utility_model,
        analysis_name=args.analysis_name,
        num_analyses=args.num_analyses,
        max_iterations=args.max_iterations,
        prompt_dir=args.prompt_dir,
        output_home=args.output_home,
        output_dir=args.output_dir,
        log_home=args.log_home,
        use_self_critique=not args.no_self_critique,
        use_VLM=not args.no_vlm,
        use_documentation=not args.no_documentation,
        log_prompts=args.log_prompts,
        max_fix_attempts=args.max_fix_attempts,
        use_deepresearch_background=args.deepresearch,
        execution_mode=args.execution_mode,
        anthropic_api_key=args.anthropic_api_key,
        **execution_kwargs,
    )

    try:
        print("🔬 Running analyses...")
        agent.run()
        print("\n✅ Analysis complete!")
        return 0
    except KeyboardInterrupt:
        print("\n⚠️ Analysis interrupted by user")
        return 1
    except Exception as e:
        print(f"❌ Error during analysis: {e}")
        return 1


if __name__ == "__main__":
    exit(main())
