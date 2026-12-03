"""Command-line entry point for ReflexRAG."""
import argparse
import json
import sys
from reflex_rag.config import Settings
from reflex_rag.logger import configure_logging
from reflex_rag.pipeline import ReflexRAG


def main() -> int:
    parser = argparse.ArgumentParser(description="Self-reflective corporate PDF RAG engine")
    parser.add_argument("question", help="Question to answer")
    parser.add_argument("--verbose", action="store_true", help="Show node traces (may contain document text)")
    parser.add_argument("--json", action="store_true", help="Print answer and evaluation metadata")
    args = parser.parse_args()
    configure_logging(args.verbose)
    try:
        result = ReflexRAG(Settings.from_env()).ask(args.question)
    except (ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        fields = ("question", "need_retrieval", "answer", "issup", "evidence", "is_use",
                  "use_reason", "retry_count", "re_written_question", "re_write_counter")
        print(json.dumps({key: result[key] for key in fields}, indent=2, ensure_ascii=False))
    else:
        print(result["answer"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
