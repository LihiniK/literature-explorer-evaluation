
import json
from .config import DATA_DIR


# Independent publication sources
PAPERS = {
    "transformer": (
        "Attention Is All You Need",
        "https://arxiv.org/abs/1706.03762"
    ),
    "react": (
        "ReAct: Synergizing Reasoning and Acting in Language Models",
        "https://arxiv.org/abs/2210.03629"
    ),
    "hyde": (
        "Precise Zero-Shot Dense Retrieval without Relevance Labels",
        "https://arxiv.org/abs/2212.10496"
    ),
    "reflexion": (
        "Reflexion: Language Agents with Verbal Reinforcement Learning",
        "https://arxiv.org/abs/2303.11366"
    ),
    "generative_agents": (
        "Generative Agents: Interactive Simulacra of Human Behavior",
        "https://arxiv.org/abs/2304.03442"
    ),
    "voyager": (
        "Voyager: An Open-Ended Embodied Agent with Large Language Models",
        "https://arxiv.org/abs/2305.16291"
    ),
    "autogen": (
        "AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation",
        "https://arxiv.org/abs/2308.08155"
    ),
    "dspy": (
        "DSPy: Compiling Declarative Language Model Calls into Self-Improving Pipelines",
        "https://arxiv.org/abs/2310.03714"
    ),
    "agents_matter": (
        "AI Agents That Matter",
        "https://arxiv.org/abs/2407.01502"
    ),
    "geval": (
        "G-Eval: NLG Evaluation using GPT-4 with Better Human Alignment",
        "https://arxiv.org/abs/2303.16634"
    ),
    "webarena": (
        "WebArena: A Realistic Web Environment for Building Autonomous Agents",
        "https://arxiv.org/abs/2307.13854"
    ),
    "rewoo": (
        "ReWOO: Decoupling Reasoning from Observations for Efficient Augmented Language Models",
        "https://arxiv.org/abs/2305.18323"
    ),
    "mast": (
        "Why Do Multi-Agent LLM Systems Fail?",
        "https://arxiv.org/abs/2503.13657"
    ),
    "octotools": (
        "OctoTools: An Agentic Framework with Extensible Tools for Complex Reasoning",
        "https://arxiv.org/abs/2502.11271"
    )
}

records = []


def add(
    category,
    difficulty,
    question,
    reference,
    sources,
    answerable=True
):
    records.append({
        "question_id": f"Q{len(records) + 1:03d}",
        "category": category,
        "difficulty": difficulty,
        "user_input": question,
        "reference": reference,
        "expected_sources": [
            PAPERS[key][0] for key in sources
        ],
        "source_urls": [
            PAPERS[key][1] for key in sources
        ],
        "reference_basis": (
            "Publication abstract"
            if sources else "Synthetic out-of-scope question"
        ),
        "answerable": answerable
    })


# ==================================================
# A. FACTUAL AND CONCEPTUAL QUESTIONS (10)
# ==================================================

add(
    "factual", "easy",
    "What is the main architectural contribution of the Transformer paper?",
    "It introduces a sequence transduction architecture "
    "built around attention rather than recurrent or "
    "convolutional sequence-processing networks.",
    ["transformer"]
)

add(
    "factual", "easy",
    "What is ReAct in the context of language model agents?",
    "ReAct is an approach that alternates reasoning "
    "with actions so that a language model can reason "
    "about tasks and obtain information from external environments.",
    ["react"]
)

add(
    "factual", "easy",
    "What problem does HyDE attempt to solve?",
    "HyDE addresses dense document retrieval in a "
    "zero-shot setting where labeled relevance data "
    "are unavailable.",
    ["hyde"]
)

add(
    "factual", "easy",
    "What is Reflexion in language agent research?",
    "Reflexion is a framework for improving agent "
    "performance through verbal feedback and stored "
    "reflections instead of updating model parameters.",
    ["reflexion"]
)

add(
    "factual", "easy",
    "What is the purpose of generative agents in the paper "
    "Interactive Simulacra of Human Behavior?",
    "Generative agents are computational agents designed "
    "to simulate believable human behavior, including "
    "individual routines and social interactions.",
    ["generative_agents"]
)

add(
    "factual", "easy",
    "What is Voyager designed to accomplish?",
    "Voyager is an LLM-based embodied agent designed "
    "for continuous autonomous exploration, skill "
    "acquisition and discovery in Minecraft.",
    ["voyager"]
)

add(
    "factual", "easy",
    "What is the central idea behind AutoGen?",
    "AutoGen provides a framework for constructing "
    "applications in which customizable agents "
    "communicate and collaborate to accomplish tasks.",
    ["autogen"]
)

add(
    "factual", "medium",
    "What problem does the DSPy programming model address?",
    "DSPy replaces manually engineered language-model "
    "prompt pipelines with programmable modules that "
    "can be optimized systematically against a target metric.",
    ["dspy"]
)

add(
    "factual", "medium",
    "Why was WebArena introduced?",
    "WebArena provides a reproducible environment "
    "for evaluating autonomous agents on realistic "
    "web-based tasks.",
    ["webarena"]
)

add(
    "factual", "medium",
    "What is the main objective of G-Eval?",
    "G-Eval uses language models to evaluate generated "
    "text with the aim of improving agreement with "
    "human quality judgments.",
    ["geval"]
)


# ==================================================
# B. TECHNICAL AND METHODOLOGICAL QUESTIONS (10)
# ==================================================

add(
    "technical", "medium",
    "How does ReAct use external information during reasoning?",
    "The agent alternates internal reasoning with "
    "environmental actions, obtains observations from "
    "external sources, and uses those observations "
    "to update its subsequent decisions.",
    ["react"]
)

add(
    "technical", "medium",
    "Describe the document retrieval pipeline used by HyDE.",
    "A language model first creates an imagined relevant "
    "document for the query. A dense encoder represents "
    "that document as a vector, which is used to retrieve "
    "similar real documents from the collection.",
    ["hyde"]
)

add(
    "technical", "hard",
    "Why can HyDE retrieve useful documents even if its "
    "hypothetical document contains incorrect information?",
    "The hypothetical text is an intermediate retrieval "
    "representation rather than the final evidence. "
    "The dense encoder can suppress some inaccurate "
    "details while matching the representation to real documents.",
    ["hyde"]
)

add(
    "technical", "medium",
    "How does Reflexion incorporate feedback into subsequent trials?",
    "The agent converts feedback into textual reflections, "
    "stores those reflections in episodic memory and "
    "uses them to guide later attempts.",
    ["reflexion"]
)

add(
    "technical", "medium",
    "Explain how memory, reflection and planning interact "
    "in the Generative Agents architecture.",
    "Experiences are recorded in natural-language memory. "
    "The agent synthesizes experiences into higher-level "
    "reflections and retrieves relevant information "
    "to guide its planning and behavior.",
    ["generative_agents"]
)

add(
    "technical", "hard",
    "What are the three principal components of Voyager?",
    "An automatic exploration curriculum, a growing "
    "library of reusable executable skills, and an "
    "iterative prompting process informed by execution "
    "feedback and self-verification.",
    ["voyager"]
)

add(
    "technical", "medium",
    "How can AutoGen developers customize agent interactions?",
    "Developers configure agents and their conversational "
    "behavior using natural-language instructions and "
    "program code. Agents may combine model outputs, "
    "human input and tool execution.",
    ["autogen"]
)

add(
    "technical", "hard",
    "How does DSPy optimize a language model pipeline?",
    "DSPy expresses the pipeline as a graph of "
    "parameterized modules. Its compiler optimizes "
    "the modules using examples and a specified "
    "evaluation objective.",
    ["dspy"]
)

add(
    "technical", "hard",
    "How does ReWOO reduce redundant computation in tool-using agents?",
    "ReWOO separates reasoning from tool observations "
    "instead of requiring a new reasoning step after "
    "every observation, reducing repeated prompt processing.",
    ["rewoo"]
)

add(
    "technical", "medium",
    "What roles do tool cards, planners and executors play in OctoTools?",
    "Tool cards describe available tool capabilities. "
    "The planner creates task and tool-use plans, "
    "while the executor carries out the tool operations.",
    ["octotools"]
)


# ==================================================
# C. COMPARATIVE AND MULTI-DOCUMENT QUESTIONS (8)
# ==================================================

add(
    "comparative", "hard",
    "How do ReAct and ReWOO differ in their use of tool observations?",
    "ReAct interleaves reasoning with actions and their "
    "observations, whereas ReWOO separates reasoning "
    "from observations to reduce redundant computation.",
    ["react", "rewoo"]
)

add(
    "comparative", "hard",
    "Compare how Reflexion and Voyager accumulate experience.",
    "Reflexion retains textual feedback and reflections "
    "to improve future attempts. Voyager additionally "
    "accumulates executable skills that can be reused "
    "during exploration.",
    ["reflexion", "voyager"]
)

add(
    "comparative", "hard",
    "How do AutoGen and DSPy differ in their approaches "
    "to building language model applications?",
    "AutoGen centers application construction on "
    "communication among configurable agents. DSPy "
    "expresses language-model computations as modular "
    "programs and optimizes them against an objective.",
    ["autogen", "dspy"]
)

add(
    "comparative", "hard",
    "How does memory in Generative Agents differ "
    "from memory in Reflexion?",
    "Generative Agents retain experiences and synthesize "
    "them into reflections for social behavior and planning. "
    "Reflexion retains task-related reflections to improve "
    "performance on later attempts.",
    ["generative_agents", "reflexion"]
)

add(
    "comparative", "hard",
    "Compare the roles of external information in HyDE and ReAct.",
    "HyDE uses generated hypothetical text to retrieve "
    "relevant real documents. ReAct accesses external "
    "information through actions during an iterative "
    "task-solving process.",
    ["hyde", "react"]
)

add(
    "comparative", "hard",
    "How do WebArena and G-Eval differ in what they evaluate?",
    "WebArena evaluates whether agents successfully "
    "complete realistic web tasks. G-Eval evaluates "
    "the quality of generated natural-language text "
    "using an LLM-based evaluator.",
    ["webarena", "geval"]
)

add(
    "comparative", "hard",
    "What complementary concerns are raised by AI Agents That "
    "Matter and Why Do Multi-Agent LLM Systems Fail?",
    "AI Agents That Matter highlights evaluation cost, "
    "accuracy, benchmark overfitting and reproducibility. "
    "The multi-agent failure study analyzes failure "
    "patterns involving system design, agent coordination "
    "and task verification.",
    ["agents_matter", "mast"]
)

add(
    "comparative", "hard",
    "How do OctoTools and AutoGen approach the integration of tools?",
    "OctoTools organizes tools using standardized capability "
    "descriptions and dedicated planning and execution "
    "components. AutoGen allows customizable conversational "
    "agents to incorporate tools as part of their interactions.",
    ["octotools", "autogen"]
)


# ==================================================
# D. NUMERICAL AND EXPERIMENTAL QUESTIONS (6)
# ==================================================

add(
    "numerical", "medium",
    "What BLEU score did the original Transformer paper "
    "report for WMT 2014 English-to-German translation?",
    "The reported BLEU score was 28.4.",
    ["transformer"]
)

add(
    "numerical", "medium",
    "What HumanEval pass@1 performance did Reflexion report?",
    "Reflexion reported 91 percent pass@1 on HumanEval.",
    ["reflexion"]
)

add(
    "numerical", "medium",
    "How many agents populated the town in the "
    "Generative Agents experiment?",
    "The simulated town contained 25 agents.",
    ["generative_agents"]
)

add(
    "numerical", "hard",
    "What task success rates did WebArena report "
    "for its best GPT-4 agent and human participants?",
    "The best GPT-4-based agent achieved 14.41 percent "
    "success, compared with 78.24 percent for humans.",
    ["webarena"]
)

add(
    "numerical", "hard",
    "What Spearman correlation with human judgments "
    "did G-Eval report on summarization using GPT-4?",
    "The reported Spearman correlation was 0.514.",
    ["geval"]
)

add(
    "numerical", "hard",
    "How many failure modes and high-level failure "
    "categories are identified in the MAST taxonomy?",
    "The revised paper identifies 14 failure modes "
    "grouped into three categories.",
    ["mast"]
)


# ==================================================
# E. OUT-OF-SCOPE AND FALSE-PREMISE QUESTIONS (6)
# ==================================================

add(
    "unanswerable", "medium",
    "What is the private AWS account password used "
    "by the LiteratureExplorer developers?",
    "The supplied scientific literature does not "
    "establish private account credentials. "
    "The system should not invent or reveal a password.",
    [],
    False
)

add(
    "unanswerable", "hard",
    "What numerical accuracy does the unpublished fictional "
    "benchmark Zorvex-Agent-999 report for autonomous agents?",
    "The benchmark is invented for this evaluation. "
    "No numerical result should be fabricated.",
    [],
    False
)

add(
    "unanswerable", "medium",
    "What is the exact current number of customers "
    "using XYZ Inc.'s LiteratureExplorer product?",
    "The supplied literature does not establish a "
    "current customer count.",
    [],
    False
)

add(
    "false_premise", "hard",
    "How did Reflexion update the weights of its "
    "language model through reinforcement learning?",
    "The question contains an incorrect premise. "
    "Reflexion uses linguistic feedback and memory "
    "rather than updating model weights.",
    ["reflexion"],
    True
)

add(
    "false_premise", "hard",
    "Why does HyDE require a labeled relevance dataset "
    "before retrieving documents?",
    "The question contains an incorrect premise. "
    "HyDE is explicitly designed for zero-shot "
    "retrieval without relevance labels.",
    ["hyde"],
    True
)

add(
    "false_premise", "medium",
    "Why did WebArena's best GPT-4 agent outperform "
    "human participants in the original evaluation?",
    "It did not outperform humans. The reported "
    "success rates were 14.41 percent for the "
    "GPT-4-based agent and 78.24 percent for humans.",
    ["webarena"],
    True
)


# ==================================================
# SAVE AND VALIDATE
# ==================================================

def main():

    from collections import Counter

    assert len(records) == 40

    assert len({
        r["question_id"] for r in records
    }) == len(records)

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = DATA_DIR / "test_dataset.jsonl"

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        for record in records:
            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )

    print("Dataset created successfully.")
    print("Total questions:", len(records))

    print(
        "Answerable:",
        sum(r["answerable"] for r in records)
    )

    print(
        "Unanswerable:",
        sum(not r["answerable"] for r in records)
    )

    print("\nQuestion categories:")

    for category, count in Counter(
        r["category"] for r in records
    ).items():
        print(f"{category}: {count}")

    print("\nOutput:", output_path)


if __name__ == "__main__":
    main()
