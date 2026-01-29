from dataclasses import dataclass, field
from ..prompt_optimization_config import PromptOptimizationConfig


def _default_naive_extra_instructions() -> dict[str, str]:
    """Default dataset-specific instructions focused on reasoning strategies."""
    return {
        "M3CoT": """Think step by step. The answer options (e.g., "Option A", "Option B") refer to labels shown IN THE IMAGE - you must look at the image to see what each option actually represents. First identify what each option label corresponds to in the image, then reason about the question using the visual information.""",
        
        "MathVista": """Think step by step. For math problems: identify the given values, set up equations, and solve carefully. For visual reasoning: extract relevant information from the diagram/chart before answering. For size/quantity comparisons: use visual cues and common sense about real-world object sizes.""",
        
        "ScienceQA_text": """Think step by step. Consider the underlying scientific principle being tested. For physical vs chemical changes: chemical changes produce new substances with different properties. For language questions: recall definitions and apply them precisely. Eliminate clearly wrong options first.""",
        
        "ScienceQA_image": """Think step by step. First extract all relevant information from the image (labels, numbers, relationships, positions). For maps: identify the specific location being asked about. For physics diagrams: note sizes, distances, and relationships. For chemistry diagrams: count particles and compare volumes.""",
        
        "MathVision": """Think step by step. This is a competition math problem. Carefully read all given conditions. For geometry: use properties of shapes, similarity, and area formulas. For algebra: set up equations from the given relationships. For patterns: identify the repeating cycle. Show your calculations.""",
        
        "AI2D": """Think step by step. The question asks about a specific label (letter/number) in the diagram. Locate that exact label in the image first, then identify what structure or part it points to. Match the labeled item to the answer choices based on what you see.""",
        
        "GQA": """Think step by step. This is a yes/no question about image content. Systematically check: (1) Does the object/attribute mentioned exist in the image? (2) Is the spatial relationship (left/right/behind/in front) correct? Answer based only on what is visually verifiable.""",
        
        "A-OKVQA": """Think step by step. This question requires knowledge beyond what's visible. First identify what the image shows, then apply relevant world knowledge: material properties (shiny metal = aluminum foil), cultural knowledge (traditional crafts, historical facts), or common sense about everyday objects.""",
        
        "BBEH": """Think step by step with extreme care. For logical reasoning: (1) List all initial facts. (2) Apply rules only when ALL antecedents are proven. (3) When rules conflict, use the stated preference to pick the winner. (4) Build the inference chain methodically. For boolean/SVG problems: evaluate sub-expressions from innermost to outermost.""",
        
        "HellaSwag": """Think step by step. This is a sentence completion from instructional text. The correct continuation should: (1) logically follow the previous step, (2) be factually plausible, (3) maintain consistent style and topic. Reject options with nonsensical claims, contradictions, or irrelevant tangents.""",
    }


@dataclass
class NaiveOptimizationConfig(PromptOptimizationConfig):
    """Config for naive optimization with dataset-specific instructions."""
    naive_extra_instructions: dict[str, str] = field(default_factory=_default_naive_extra_instructions)