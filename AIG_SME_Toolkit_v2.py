#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AIG SME Toolkit – Enhanced Streamlit GUI
Deconstruct & Reconstruct + Cognitive Misconception Mapping (CMM)

Features:
- Transparent LLM reasoning with expandable rationales
- Individual component regeneration (stem, question, each distractor)
- Source-aware validation (imported materials → LLM knowledge)
- 10 model-based distractors with feature overlap visualization
- Downloadable items with full reasoning traces

Requirements:
    pip install streamlit openai PyPDF2

==============================================================================
THEORETICAL RATIONALE
==============================================================================

1. DECONSTRUCT & RECONSTRUCT METHOD FOR HIGH-ORDER THINKING ITEMS

Rationale:
The Deconstruct & Reconstruct method addresses a fundamental challenge in automatic 
item generation: preventing the LLM from merely copying surface features of example 
items rather than understanding the underlying cognitive architecture.

Traditional AIG approaches often use template-based generation or simple paraphrasing,
which can lead to:
- Shallow cognitive demand (asking trivial variations of the same question)
- Instability in difficulty (small wording changes cause unpredictable difficulty shifts)
- Poor construct validity (items test recall rather than higher-order thinking)

The D&R method solves this by training the LLM to reason explicitly about TWO 
orthogonal dimensions:

A) COGNITIVE COMPLEXITY AXIS (Procedural/Mental Operations):
   - Based on Bloom's taxonomy (Remember → Understand → Apply → Analyze → Evaluate → Create)
   - Operationalized as number of reasoning steps, need to integrate multiple cues,
     requirement to compare/prioritize/evaluate alternatives
   - Example: "Analyze" level requires identifying relationships between concepts,
     distinguishing relevant from irrelevant information

B) CONTENT KNOWLEDGE COMPLEXITY AXIS (Domain Concepts):
   - Number of domain concepts required (e.g., pathophysiology + diagnostics + treatment)
   - Depth of relationships (simple associations vs. causal mechanisms vs. conditional logic)
   - Integration requirements (within-domain vs. cross-domain knowledge)
   - Example: ACS item requires understanding of cardiac pathology, ECG interpretation,
     risk stratification, and emergency protocols

By explicitly deconstructing items along these axes BEFORE generation, the LLM:
1. Identifies the TARGET cognitive operations (what mental work the examinee must do)
2. Identifies the KEY domain concepts and their interrelationships
3. Represents both as structured features (not just text)
4. RECONSTRUCTS new items that preserve these features while varying surface form

This creates items that are:
- Cognitively isomorphic (same difficulty/cognitive demand as exemplars)
- Content-aligned (test intended domain knowledge, not confounds)
- Diverse in surface features (reducing item cloning and memorization)

Evidence base:
- Cognitive load theory (Sweller): separating intrinsic vs. extraneous complexity
- Item modeling research (Gierl, Haladyna): generative frameworks preserve psychometric properties
- Educational taxonomy alignment (Anderson & Krathwohl): explicit cognitive level targeting

2. COGNITIVE MISCONCEPTION MAPPING (CMM) FOR DISTRACTOR MODELING

Rationale:
Effective distractors are the cornerstone of valid multiple-choice items, yet they are
notoriously difficult to generate automatically. Poor distractors are either:
- Too implausible (non-functional, chosen by <5% of examinees)
- Too similar to the key (creating multiple defensible answers)
- Random/arbitrary (lacking diagnostic value for identifying misconceptions)

The Cognitive Misconception Mapping (CMM) models distractors as OVERLAPPING FEATURE SETS
in the knowledge space, analogous to feature mapping in CMM.

Conceptual model:
- The CORRECT option represents a complete feature set: [A, B, C, D]
  Example: "Obtain ECG immediately" = [acute presentation, cardiac risk, time-sensitive, 
  diagnostic priority, standard of care]

- Each DISTRACTOR shares SOME but not ALL features with the key:
  Distractor 1: [A, B, C, X] - shares most features but violates ONE critical feature
  Example: "Schedule stress test in 2 weeks" = [cardiac evaluation, diagnostic approach]
  but LACKS [time-sensitive, acute care] → plausible but dangerous delay
  
  Distractor 2: [A, B, Y, Z] - shares domain context but wrong action category
  Example: "Reassure and discharge" = [addresses patient concern]
  but LACKS [cardiac workup, risk stratification] → premature closure error
  
  Distractor 3: [A, W, Y, Z] - superficial similarity but wrong mechanism
  Example: "Lifestyle modification only" = [cardiac prevention]
  but LACKS [acute intervention, diagnosis first] → confuses prevention with treatment

By instructing the LLM to:
1. IDENTIFY the key features that make the correct answer correct
2. GENERATE alternatives that share plausible features (domain relevance, partial correctness)
3. ENSURE each distractor violates at least one CRITICAL feature
4. PROVIDE rationales explaining the feature overlap AND the critical difference

This creates distractors that are:
- Plausible (share enough features to attract examinees with partial knowledge)
- Diagnostic (each distractor maps to a specific misconception or incomplete reasoning)
- Defensibly wrong (clear rationale for why each violates a critical feature)
- Educationally valuable (post-test review reveals the distinguishing features)

Evidence base:
- Distractor rationale research (Haladyna & Rodriguez): effective distractors target 
  common errors and misconceptions
- Cognitive diagnosis models (Tatsuoka): items should discriminate between knowledge states
- Feature-based categorization theory (Smith & Medin): experts use feature bundles for 
  clinical reasoning
- Near-miss analysis in medical education: learning occurs at boundaries between 
  correct and plausible-but-incorrect

Integration:
When combined, D&R + Cognitive Misconception Mapping (CMM) creates a principled AIG system where:
- Items target specific cognitive levels (via deconstruction of mental operations)
- Items test intended knowledge (via content feature specification)
- Distractors are model-based (via feature overlap engineering)
- SME editing preserves psychometric integrity (via LLM evaluation feedback)

This approach shifts AIG from "text generation" to "cognitive engineering," producing
items with predictable psychometric properties suitable for high-stakes assessment.

==============================================================================
"""

import streamlit as st
from pathlib import Path
from openai import OpenAI
import json
import uuid
import os
import sqlite3
import re
import urllib.error
import urllib.request
from datetime import datetime
from typing import List, Dict, Any, Optional, Protocol, Literal, Union
import io
from pydantic import BaseModel, Field
import numpy as np
import time

# Try to import PyPDF2 for PDF handling
try:
    import PyPDF2
    HAS_PDF = True
except ImportError:
    HAS_PDF = False
    st.warning("PyPDF2 not installed. PDF upload disabled. Install with: pip install PyPDF2")

# ============================================================
# Core Data Models (Pydantic Schemas)
# ============================================================

class EncoderOutput(BaseModel):
    cognitive_operations: List[str] = Field(description="The mental operations the examinee must perform (e.g., analyze relationships, prioritize actions).")
    reasoning_steps: int = Field(description="How many reasoning steps are required.")
    why_this_level: str = Field(description="Explanation of why this requires the target cognitive level.")
    content_concepts: List[str] = Field(description="The domain concepts that must be integrated.")
    concept_relationships: str = Field(description="How concepts interact in this scenario.")
    surface_features: List[str] = Field(description="Superficial details that do not affect the underlying construct (e.g., patient age, setting).")
    quality_risks: List[str] = Field(description="Potential issues or construct-irrelevant variance in the item.")

class DecoderOutput(BaseModel):
    validation_status: Literal["PASS", "NEEDS_REVISION", "FAIL"] = Field(description="Overall validation verdict.")
    surface_match_score: float = Field(description="Score (0-1) representing surface feature fidelity.")
    cognitive_match_score: float = Field(description="Score (0-1) representing cognitive operations fidelity.")
    task_match_score: float = Field(description="Score (0-1) representing the fidelity of the task model.")
    missing_features: List[str] = Field(description="Features expected but missing.")
    misleading_features: List[str] = Field(description="Features present that might confuse the examinee.")
    final_score: float = Field(description="Weighted overall score (0-1).")

class DistractorOption(BaseModel):
    text: str = Field(description="The option text.")
    is_correct: bool = Field(description="True if this is the correct expected answer.")
    shared_features: List[str] = Field(description="Features shared with the correct answer (plausibility).")
    violated_feature: str = Field(description="The critical feature this option lacks or violates (making it wrong). 'None' if correct.")
    misconception_mapped: str = Field(description="The specific learner misconception this distractor targets.")

class DistractorOutput(BaseModel):
    key_features: List[str] = Field(description="The critical features required for a correct answer.")
    feature_explanations: Dict[str, str] = Field(description="Why each key feature is critical.")
    options: List[DistractorOption] = Field(description="The generated options, including the correct one.")

class RationaleOutput(BaseModel):
    candidate_facing: str = Field(description="Simple, teaching-oriented explanation suitable for students.")
    sme_facing: str = Field(description="Technical explanation using required features and decision logic.")
    audit_facing: str = Field(description="Evidence trace, uncertainty notes, and explicit grounding based on sources.")

# ============================================================
# Provider Abstraction Interface
# ============================================================

class LLMProvider(Protocol):
    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_input: str,
        schema: type[BaseModel],
        model: str,
        temperature: float = 1.0,
        request_id: str = None,
        agent_type: str = "Unknown"
    ) -> BaseModel:
        ...

class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class ClaudeProvider:
    """Use Claude Messages directly. No OpenAI client or remote embeddings."""
    name = "Anthropic"

    def __init__(self, api_key):
        self._key = api_key

    def generate_json(self, prompt, model, system="Return the requested JSON object."):
        if not model.startswith("claude-"):
            raise ValueError("Select a Claude model.")
        payload = {
            "model": model, "max_tokens": 8192,
            "system": system + " Respond with only one valid JSON object, without Markdown.",
            "messages": [{"role": "user", "content": prompt}],
        }
        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages",
            data=json.dumps(payload).encode("utf-8"),
            headers={"x-api-key": self._key, "anthropic-version": "2023-06-01",
                     "Content-Type": "application/json"},
        )
        try:
            with urllib.request.build_opener(_NoRedirect).open(req, timeout=120) as response:
                data = json.loads(response.read(4_000_000))
            if data.get("stop_reason") != "end_turn":
                raise ValueError
            raw = "".join(b["text"] for b in data["content"] if b.get("type") == "text").strip()
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.I)
            result = json.loads(raw)
            if not isinstance(result, dict):
                raise ValueError
            return result
        except urllib.error.HTTPError as exc:
            raise ValueError(f"Claude request failed (HTTP {exc.code}). Check key, model and quota.") from None
        except (ValueError, KeyError, TypeError, AttributeError, OSError):
            raise ValueError("Claude did not return a complete JSON response.") from None

    def generate_structured(self, *, system_prompt, user_input, schema, model,
                            temperature=1.0, request_id=None, agent_type="Unknown"):
        system = system_prompt + "\nRequired JSON schema: " + json.dumps(schema.model_json_schema())
        return schema.model_validate(self.generate_json(user_input, model, system))


class OpenAIProvider:
    name = "OpenAI"

    def __init__(self, api_key: str):
        self.client = OpenAI(api_key=api_key, base_url="https://api.openai.com/v1")

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_input: str,
        schema: type[BaseModel],
        model: str,
        temperature: float = 1.0,
        request_id: str = None,
        agent_type: str = "Unknown"
    ) -> BaseModel:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_input}
        ]
        
        # o-series models do not support temperature or system roles in the same way,
        # but the latest openai client SDK handles standardizations.
        # We enforce structured outputs strictly using `response_format`.
        
        kwargs = {
            "model": model,
            "messages": messages,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": schema.__name__,
                    "schema": schema.model_json_schema()
                }
            }
        }
        
        if not model.startswith("o") and not model.startswith(("gpt-5", "gpt-6")):
            kwargs["temperature"] = temperature
            
        try:
            import streamlit as _st
            re = _st.session_state.get("_reasoning_effort")
            if re and model.startswith(("gpt-5", "gpt-6")):
                kwargs["reasoning_effort"] = re
        except Exception:
            pass

        if self.client.api_key.startswith("sk-dummy"):
            time.sleep(1)
            # Create a mock response
            mock_data = {}
            for field_name, field_info in schema.model_fields.items():
                if field_info.annotation == str:
                    mock_data[field_name] = "Mocked Text Value"
                elif field_info.annotation == float:
                    mock_data[field_name] = 0.85
                elif field_info.annotation == int:
                    mock_data[field_name] = 1
                elif field_info.annotation == list or hasattr(field_info.annotation, '__origin__'):
                    if field_name == "options":
                        # Provide mock distractors explicitly as DistractorOption
                        try:
                            mock_data["options"] = [DistractorOption(text=f"Mock Option {i}", is_correct=(i==0), shared_features=["F1"], violated_feature="F2", misconception_mapped="Mock error") for i in range(4)]
                        except NameError:
                            mock_data["options"] = [{"text": f"Mock Option {i}", "is_correct": i==0, "shared_features": ["F1"], "violated_feature": "F2", "misconception_mapped": "Mock error"} for i in range(4)]
                    else:
                        mock_data[field_name] = ["Mocked List Item"]
                elif field_info.annotation == dict:
                    mock_data[field_name] = {}
                else:
                    mock_data[field_name] = "Mock"
            return schema(**mock_data)

        start_time = time.time()
        response = self.client.chat.completions.create(**kwargs)
        latency_ms = int((time.time() - start_time) * 1000)
        
        content = response.choices[0].message.content
        parsed = schema.model_validate_json(content)
        
        # Log this agent run to DB
        prompt_version = "1.0"
        try:
            conn = sqlite3.connect("aig_platform.db")
            c = conn.cursor()
            run_id = str(uuid.uuid4())
            req_id_val = request_id if request_id else "no_req_id"
            c.execute("INSERT INTO agent_runs (id, request_id, agent_type, model_provider, model_name, prompt_version, input_payload, output_payload, latency_ms) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                      (run_id, req_id_val, agent_type, "OpenAI", model, prompt_version, user_input, content, latency_ms))
            conn.commit()
            conn.close()
        except Exception:
            pass
            
        return parsed

# ============================================================
# Retrieval (RAG) Helpers
# ============================================================

def chunk_text(text: str, chunk_size=1000, overlap=200) -> List[str]:
    """Simple character-based text chunker."""
    if not text:
        return []
    chunks = []
    start = 0
    text_len = len(text)
    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            # Try to find a good breaking point (newline or period)
            last_newline = text.rfind('\n', start, end)
            last_period = text.rfind('. ', start, end)
            break_point = max(last_newline, last_period)
            if break_point > start + chunk_size // 2:
                end = break_point + 1
        chunks.append(text[start:end].strip())
        start = end - overlap
        if start < 0:
            start = 0
        if end >= text_len:
            break
    return [c for c in chunks if len(c) > 50]

def get_embedding(client: OpenAI, text: str, model="text-embedding-3-small") -> List[float]:
    """Get embedding vector for a single string"""
    if client.api_key.startswith("sk-dummy"):
        return [0.1] * 1536
        
    try:
        response = client.embeddings.create(input=[text.replace('\n', ' ')], model=model)
        return response.data[0].embedding
    except Exception:
        st.error("Embedding error. Check the selected model, credentials and input, then retry.")
        return []

def retrieve_context(client: OpenAI, query: str, vector_index: List[Dict], top_k=3, threshold=0.1) -> str:
    """Retrieve top-K chunks from the vector index using cosine similarity."""
    if not vector_index or not query:
        return ""
    
    query_emb = get_embedding(client, query)
    if not query_emb:
        return ""
    
    q_vec = np.array(query_emb)
    
    results = []
    for doc in vector_index:
        doc_vec = np.array(doc['embedding'])
        # Cosine similarity assuming normalized vectors
        sim = np.dot(q_vec, doc_vec) / (np.linalg.norm(q_vec) * np.linalg.norm(doc_vec))
        if sim >= threshold:
            results.append((sim, doc))
            
    results.sort(key=lambda x: x[0], reverse=True)
    top_results = results[:top_k]
    
    if not top_results:
        return ""
        
    combined = "\n\n---\n\n".join([
        f"SOURCE ({r[1]['source']}):\n{r[1]['text']}"
        for r in top_results
    ])
    return combined

# ============================================================
# Persistence Layer (SQLite)
# ============================================================

def init_db(db_path="aig_platform.db"):
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    
    # Core tables from specification
    c.executescript('''
        CREATE TABLE IF NOT EXISTS authoring_requests (
            id TEXT PRIMARY KEY,
            mode TEXT,
            domain TEXT,
            objective TEXT,
            target_population TEXT,
            target_cognitive_level TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        
        CREATE TABLE IF NOT EXISTS items (
            id TEXT PRIMARY KEY,
            request_id TEXT,
            stem TEXT,
            question TEXT,
            status TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(request_id) REFERENCES authoring_requests(id)
        );
        
        CREATE TABLE IF NOT EXISTS agent_runs (
            id TEXT PRIMARY KEY,
            request_id TEXT,
            agent_type TEXT,
            model_provider TEXT,
            model_name TEXT,
            prompt_version TEXT,
            input_payload TEXT,
            output_payload TEXT,
            latency_ms INTEGER,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        
        CREATE TABLE IF NOT EXISTS item_feedback (
            id TEXT PRIMARY KEY,
            item_id TEXT,
            rating TEXT,
            feedback_text TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(item_id) REFERENCES items(id)
        );
    ''')
    conn.commit()
    conn.close()

# Initialize Database on load
init_db()

# ============================================================
# Core Agents (Mode B & Beyond)
# ============================================================

def run_encoder_agent(provider: LLMProvider, item_text: str, domain: str, cognitive_level: str, model: str, temperature: float = 1.0) -> Optional[EncoderOutput]:
    """
    Encoder Agent (Mode B)
    Decomposes an existing item into deep features, surface features, required key features, and risks.
    """
    system_prompt = "You are an expert psychometrician and item encoder. Your job is to decompose the provided item into its core cognitive and content features."
    user_input = f"""
Please decompose the following {domain} item (target cognitive level: {cognitive_level}):

{item_text}

Extract the exact cognitive operations required, reasoning steps, domain concepts, relationships, surface features (construct-irrelevant details like names/settings), and potential quality risks (e.g., negative phrasing, window dressing).
"""
    try:
        return provider.generate_structured(
            system_prompt=system_prompt,
            user_input=user_input,
            schema=EncoderOutput,
            model=model,
            temperature=temperature
        )
    except Exception:
        st.error("Encoder Agent Error. Check the selected model, credentials and input, then retry.")
        return None

def run_decoder_agent(provider: LLMProvider, encoder_output: EncoderOutput, original_item: str, model: str, temperature: float = 1.0) -> Optional[DecoderOutput]:
    """
    Decoder/Validation Agent (Mode B)
    Reconstructs the task model from the encoded representation and compares it with the source item.
    """
    system_prompt = "You are an expert item validator. Your job is to review the decomposed features of an item and evaluate how well they match the originally intended construct and cognitive demands, providing a final verdict."
    
    encoded_json = encoder_output.model_dump_json(indent=2)
    user_input = f"""
Original Item:
{original_item}

Decomposed Features (from Encoder):
{encoded_json}

Evaluate the item. Provide a surface match score, cognitive match score, and task match score (all 0 to 1). Calculate the final weighted score (0.2*Surface + 0.4*Cognitive + 0.4*Task). Identify missing and misleading features. Give a final verdict (PASS, NEEDS_REVISION, FAIL).
"""
    try:
        result = provider.generate_structured(
            system_prompt=system_prompt,
            user_input=user_input,
            schema=DecoderOutput,
            model=model,
            temperature=temperature
        )
        scores = (result.surface_match_score, result.cognitive_match_score, result.task_match_score)
        if not all(0 <= score <= 1 for score in scores):
            raise ValueError("Invalid match score")
        result.final_score = round(0.2 * scores[0] + 0.4 * scores[1] + 0.4 * scores[2], 6)
        return result
    except Exception:
        st.error("Decoder Agent Error. Check the selected model, credentials and input, then retry.")
        return None

def run_rationale_agent(provider: LLMProvider, encoder_output: EncoderOutput, item_text: str, sources: str, model: str, temperature: float = 1.0) -> Optional[RationaleOutput]:
    """
    Rationale Agent
    Generates structured rationales (Candidate, SME, Audit) based on the encoder's breakdown.
    """
    system_prompt = "You are an expert medical educator and psychometrician. Your job is to generate three distinct types of rationales for an assessment item."
    
    encoded_json = encoder_output.model_dump_json(indent=2)
    user_input = f"""
Item Text:
{item_text}

Decomposed Features:
{encoded_json}

Source Materials Reference:
{sources if sources else "None provided."}

Generate three rationales:
1. candidate_facing: Simple, teaching-oriented explanation.
2. sme_facing: Technical explanation referencing the required features and clinical decision logic.
3. audit_facing: Evidence trace documenting uncertainty and explicit grounding to the sources.
"""
    try:
        return provider.generate_structured(
            system_prompt=system_prompt,
            user_input=user_input,
            schema=RationaleOutput,
            model=model,
            temperature=temperature
        )
    except Exception:
        st.error("Rationale Agent Error. Check the selected model, credentials and input, then retry.")
        return None

def run_distractor_agent(
    provider: LLMProvider, 
    stem: str, 
    question: str, 
    num_options: int, 
    sources: str, 
    sample_template: str, 
    model: str, 
    temperature: float = 1.0
) -> Optional[DistractorOutput]:
    """
    Distractor Agent (Mode A & C)
    Generates structured options based on the Cognitive Misconception Mapping (CMM).
    """
    system_prompt = "You are an expert psychometrician and item writer. Your job is to create plausible distractors and one correct answer using the Cognitive Misconception Mapping (CMM)."
    
    source_instruction = f"\n\nSource material to ground content:\n{sources}" if sources else ""
    template_instruction = f"\n\nREFERENCE STRUCTURE:\n{sample_template}" if sample_template else ""
    
    user_input = f"""
Given this scenario and question:
Scenario: {stem}
Question: {question}{source_instruction}{template_instruction}

TASK:
1) Identify the KEY FEATURES required for a correct answer and explain why each is critical.
2) Generate {num_options} options.
3) Exactly ONE option must be marked 'is_correct' = true.
4) Distractors (is_correct = false) should share *some* key features (shared_features) for plausibility, but exactly identify the *violating/missing* feature (violated_feature).
5) Map each distractor to a specific learner misconception (misconception_mapped).
"""
    try:
        return provider.generate_structured(
            system_prompt=system_prompt,
            user_input=user_input,
            schema=DistractorOutput,
            model=model,
            temperature=temperature
        )
    except Exception:
        st.error("Distractor Agent Error. Check the selected model, credentials and input, then retry.")
        return None

# ============================================================
# Legacy LLM Functions (To Be Migrated)
# ============================================================

def _build_api_kwargs(model: str, messages: list, temperature: float, response_format: dict = None) -> dict:
    """Helper to handle o-series vs standard model kwargs"""
    kwargs = {"model": model, "messages": messages}
    if not model.startswith("o") and not model.startswith(("gpt-5", "gpt-6")):
        kwargs["temperature"] = temperature
    if response_format:
        kwargs["response_format"] = response_format
    
    try:
        import streamlit as _st
        re = _st.session_state.get("_reasoning_effort")
        if re and model.startswith(("gpt-5", "gpt-6")):
            kwargs["reasoning_effort"] = re
    except Exception:
        pass
    return kwargs

def _generate_json(client, prompt, model, temperature):
    if isinstance(client, ClaudeProvider):
        result = client.generate_json(prompt, model)
    else:
        response = client.chat.completions.create(
            **_build_api_kwargs(model, [{"role": "user", "content": prompt}], temperature, {"type": "json_object"})
        )
        result = json.loads(response.choices[0].message.content)
    if not isinstance(result, dict):
        raise ValueError("Expected a JSON object.")
    return result


def generate_stem_with_reasoning(
    client: Union[OpenAI, ClaudeProvider],
    domain: str,
    subtopic: str,
    cognitive_level: str,
    source_context: str = "",
    sample_template: str = "",
    model: str = "gpt-4o",
    temperature: float = 0.7
) -> Dict[str, Any]:
    """Generate clinical stem with D&R reasoning"""
    if not isinstance(client, ClaudeProvider) and client.api_key.startswith("sk-dummy"):
        return {
            "stem": f"A patient presents with {subtopic}. What is the next best step?",
            "deconstruct_reasoning": {
                "cognitive_operations": ["Recall"],
                "reasoning_steps": "1 step",
                "why_this_level": "Mock reasoning",
                "content_concepts": ["Mock concept"],
                "concept_relationships": "Mock relation",
                "source_alignment": "Aligned to mock"
            }
        }
    
    source_instruction = f"\n\nSource material to ground content:\n{source_context}" if source_context else ""
    template_instruction = f"\n\nREFERENCE STRUCTURE (Analyze this for style and complexity):\n{sample_template}" if sample_template else ""
    
    prompt = f"""
You are an expert psychometrician and clinical educator generating high-stakes assessment items.

Create a clinical scenario (stem) for:
Domain: {domain}
Subtopic: {subtopic}
Target Cognitive Level: {cognitive_level} (Bloom's Taxonomy){source_instruction}{template_instruction}

Using the Deconstruct & Reconstruct Method:

1) DECONSTRUCT what a {cognitive_level}-level scenario in this subtopic requires:
   - What cognitive operations must the examinee perform? (e.g., synthesize multiple findings, distinguish similar presentations)
   - How many reasoning steps are appropriate?
   - What core content concepts and relationships must be included?

2) RECONSTRUCT the scenario:
   - Generate a realistic clinical vignette (patient demographics, setting, chief complaint, HPI, relevant vitals/labs)
   - Do NOT include the question yet (just the scenario text)
   - If sources are provided, ensure clinical details align strictly with them

Output as JSON:
{{
  "stem": "A 55-year-old patient presents to the ED...",
  "deconstruct_reasoning": {{
    "cognitive_operations": ["List of mental operations required"],
    "reasoning_steps": "Description of the reasoning path",
    "why_this_level": "Why this specific scenario hits the {cognitive_level} target",
    "content_concepts": ["List of key domain concepts embedded"],
    "concept_relationships": "How the concepts interact in this scenario",
    "source_alignment": "How the clinical details align with provided sources"
  }}
}}
"""
    try:
        result = _generate_json(client, prompt, model, temperature)
        if not isinstance(result.get("stem"), str) or not isinstance(result.get("deconstruct_reasoning"), dict):
            raise ValueError("Incomplete response.")
        return result
    except Exception:
        st.error("Error generating stem. Check the selected model, credentials and input, then retry.")
        return None

def generate_question_with_reasoning(
    client: Union[OpenAI, ClaudeProvider],
    stem: str,
    cognitive_level: str,
    source_context: str = "",
    sample_template: str = "",
    model: str = "gpt-4o",
    temperature: float = 0.4
) -> Dict[str, Any]:
    """Generate question with D&R reasoning"""
    
    source_instruction = f"\n\nSource material for validation:\n{source_context}" if source_context else ""
    
    template_instruction = f"\n\nREFERENCE: Analyze this sample item for question style and structure:\n{sample_template}" if sample_template else ""
    
    prompt = f"""
Given this clinical scenario:
{stem}

Target Cognitive Level: {cognitive_level}{source_instruction}{template_instruction}

Using Deconstruct & Reconstruct Method:

1) ANALYZE what cognitive operation the question should elicit:
   - To achieve {cognitive_level}-level thinking, what must the examinee DO mentally?
   - What decision point or reasoning challenge should the question pose?

2) RECONSTRUCT an appropriate question:
   - Frame the question to require the identified cognitive operation
   - Ensure it flows naturally from the scenario
   - Make it clear and unambiguous

Output as JSON:
{{
  "question": "What is the most appropriate...",
  "reconstruct_reasoning": {{
    "target_operation": "The specific cognitive operation (e.g., 'prioritize urgent actions', 'differentiate diagnoses')",
    "why_appropriate": "Why this question achieves {cognitive_level}-level thinking",
    "stem_connection": "How the question naturally follows from the scenario"
  }}
}}
"""
    
    try:
        result = _generate_json(client, prompt, model, temperature)
        if not isinstance(result.get("question"), str) or not isinstance(result.get("reconstruct_reasoning"), dict):
            raise ValueError("Incomplete response.")
        return result
    except Exception:
        st.error("Error generating question. Check the selected model, credentials and input, then retry.")
        return None

def generate_options_with_reasoning(
    client: Union[OpenAI, ClaudeProvider],
    stem: str,
    question: str,
    num_options: int = 11,
    source_context: str = "",
    sample_template: str = "",
    model: str = "gpt-4o",
    temperature: float = 0.5
) -> Dict[str, Any]:
    """Generate 11 options (including 1 likely correct) using Cognitive Misconception Mapping (CMM)"""
    
    source_instruction = f"\n\nSource material for validation:\n{source_context}" if source_context else ""
    
    template_instruction = f"\n\nREFERENCE: Analyze this sample item for option style and plausibility patterns:\n{sample_template}" if sample_template else ""
    
    prompt = f"""
Using the COGNITIVE MISCONCEPTION MAPPING (CMM) to create model-based options.

Scenario: {stem}
Question: {question}{source_instruction}{template_instruction}

TASK:
1) IDENTIFY what would make an answer CORRECT:
   - List the key features a correct answer should have (e.g., time-sensitivity, diagnostic priority, safety, clinical indication)
   - Explain why each feature is critical

2) GENERATE {num_options} OPTIONS as overlapping feature sets:
   - Option 1: The MOST LIKELY correct answer (contains all critical features)
   - Options 2-{num_options}: Plausible alternatives that share SOME but not ALL critical features
   - Vary the degree of overlap (some close near-misses, some obvious errors)
   - Ensure each targets a specific misconception or incomplete reasoning

3) EXPLAIN the CMM logic for EACH option:
   - Which features does it share? (overlap = plausibility)
   - Which critical feature does it lack or violate? (gap = why it might be wrong)
   - What clinical reasoning does it represent?

Output as JSON:
{{
  "key_features": ["feature 1", "feature 2", ...],
  "feature_explanations": {{
    "feature 1": "why this is critical",
    "feature 2": "why this is critical"
  }},
  "options": [
    {{
      "text": "Option text",
      "is_likely_correct": true/false,
      "shared_features": ["feature A", "feature B"],
      "violated_feature": "critical feature X (or 'none' if likely correct)",
      "cmm_reasoning": "This shares [features] making it plausible, but violates [feature] because...",
      "clinical_reasoning": "What this option represents clinically"
    }},
    ... ({num_options} total)
  ]
}}
"""
    
    try:
        return _generate_json(client, prompt, model, temperature)
    except Exception:
        st.error("Error generating options. Check the selected model, credentials and input, then retry.")
        return None

def regenerate_single_option(
    provider: LLMProvider,
    stem: str,
    question: str,
    existing_options: List[str],
    key_features: List[str],
    source_context: str = "",
    model: str = "gpt-4o",
    temperature: float = 0.6
) -> Optional[DistractorOption]:
    """Regenerate a single option avoiding duplicates using structured output."""
    system_prompt = "You are an expert psychometrician. Generate ONE new option using the Cognitive Misconception Mapping (CMM)."
    
    user_input = f"""
Scenario: {stem}
Question: {question}
Key Features: {', '.join(key_features)}

Existing options (avoid duplicating these):
{json.dumps(existing_options, indent=2)}

Create a NEW option that:
- Shares some key features (plausibility)
- May or may not have all critical features
- Is distinct from existing options
- Represents a different clinical reasoning path or targets a specific misconception.
"""
    try:
        return provider.generate_structured(
            system_prompt=system_prompt,
            user_input=user_input,
            schema=DistractorOption,
            model=model,
            temperature=temperature
        )
    except Exception:
        st.error("Error regenerating option. Check the selected model, credentials and input, then retry.")
        return None

def validate_component(
    client: Union[OpenAI, ClaudeProvider],
    component_type: str,
    component_text: str,
    source_context: str = "",
    domain: str = "",
    model: str = "gpt-4o",
    temperature: float = 0.3
) -> Dict[str, Any]:
    """Validate component against sources first, then LLM knowledge"""
    
    source_priority = "PRIMARY VALIDATION SOURCE (check this first):" if source_context else "NO SOURCE PROVIDED - validate against general medical knowledge:"
    
    prompt = f"""
Validate this {component_type} for a {domain} assessment item.

{component_type.upper()}:
{component_text}

{source_priority}
{source_context if source_context else "Use standard medical knowledge and current clinical guidelines."}

VALIDATION CHECKLIST:
1) Content Accuracy:
   - Is the information factually correct?
   - Does it align with current evidence/guidelines?
   - Any contradictions with source material?

2) Source Alignment (if source provided):
   - Which specific parts align with the source?
   - Quote the relevant source text
   - Any deviations from the source?

3) Clinical Appropriateness:
   - Is this realistic for clinical practice?
   - Any safety concerns?
   - Appropriate for the specified domain?

4) Recommendations:
   - Accept as-is
   - Suggest specific revisions
   - Flag critical issues

Output as JSON:
{{
  "validation_status": "PASS" or "NEEDS_REVISION" or "FAIL",
  "content_accuracy": "Assessment",
  "source_alignment": {{
    "aligned": true/false,
    "source_quote": "Relevant quote from source (if applicable)",
    "deviations": "Any differences from source"
  }},
  "clinical_appropriateness": "Assessment",
  "recommendations": ["recommendation 1", "recommendation 2"],
  "critical_issues": ["issue 1"] or []
}}
"""
    
    try:
        return _generate_json(client, prompt, model, temperature)
    except Exception:
        st.error("Error validating component. Check the selected model, credentials and input, then retry.")
        return None

# ============================================================
# Source Material Processing
# ============================================================

def extract_text_from_pdf(file) -> str:
    """Extract text from uploaded PDF"""
    if not HAS_PDF:
        return "PDF processing not available. Install PyPDF2."
    
    try:
        pdf_reader = PyPDF2.PdfReader(file)
        text = []
        for page in pdf_reader.pages:
            text.append(page.extract_text())
        return "\n\n".join(text)
    except Exception as e:
        return f"Error reading PDF: {e}"

def process_uploaded_file(file) -> str:
    """Process uploaded file and extract text"""
    if file.type == "application/pdf":
        return extract_text_from_pdf(file)
    elif file.type == "text/plain":
        return file.read().decode("utf-8")
    else:
        return "Unsupported file type. Please upload PDF or TXT files."

# ============================================================
# Streamlit App
# ============================================================

def _provider_for(name, supplied_key):
    is_claude = name == "Claude"
    env = "ANTHROPIC_API_KEY" if is_claude else "OPENAI_API_KEY"
    key = supplied_key or os.getenv(env, "").strip()
    if not key:
        st.info(f"Enter your {name} API key to continue.")
        st.stop()
    if (not key.isascii() or not key.isprintable() or " " in key or
            (key.startswith("sk-") and key.startswith("sk-ant-") != is_claude)):
        st.warning(f"Check the key entered for {name}.")
        st.stop()
    return ClaudeProvider(key) if is_claude else OpenAIProvider(key)


def _review_component(reviewer, model, kind, text, domain, context):
    client = reviewer if isinstance(reviewer, ClaudeProvider) else reviewer.client
    result = validate_component(client, kind, text, context, domain, model=model)
    if result is None:
        return None
    if (result.get("validation_status") not in ("PASS", "NEEDS_REVISION", "FAIL")
            or not isinstance(result.get("source_alignment"), dict)):
        st.error("Incomplete review. Check the component and retry.")
        return None
    result["review_provider"] = reviewer.name
    result["review_model"] = model
    result["source_context_used"] = bool(context)
    return result


def _invalidate_reviews():
    st.session_state.validations = {}


def _clear_keys():
    _invalidate_reviews()
    for name in ("toolkit_openai_key", "toolkit_claude_key"):
        st.session_state[name] = ""


def _source_context(client, query):
    sources = st.session_state.source_materials
    if not sources:
        return ""
    if isinstance(client, ClaudeProvider):
        # Keep retrieval local even if the session also has an OpenAI key.
        terms = set(re.findall(r"\w{3,}", query.lower()))
        ranked = []
        for source in sources:
            text = source["content"]
            for chunk in chunk_text(text) or [text]:
                score = len(terms.intersection(re.findall(r"\w{3,}", chunk.lower())))
                if score:
                    ranked.append((score, source["name"], chunk))
        ranked.sort(key=lambda row: -row[0])
        return "\n---\n".join(f"SOURCE: {name}\n{text}" for _, name, text in ranked[:5])
    if st.session_state.vector_index:
        return retrieve_context(client, query, st.session_state.vector_index, top_k=5)
    return "\n---\n".join(f"SOURCE: {s['name']}\n{s['content']}" for s in sources)


def _index_source(client, text, name):
    if isinstance(client, ClaudeProvider):
        return
    for chunk in chunk_text(text):
        vector = get_embedding(client, chunk)
        if vector:
            st.session_state.vector_index.append({"source": name, "text": chunk, "embedding": vector})


def main():
    st.set_page_config(
        page_title="AIG SME Toolkit - Enhanced",
        page_icon="🧠",
        layout="wide"
    )
    
    # Custom CSS for better layout
    st.markdown("""
    <style>
    .reasoning-box {
        background-color: #f0f2f6;
        padding: 10px;
        border-radius: 5px;
        margin: 10px 0;
    }
    .validation-pass {
        background-color: #d4edda;
        padding: 10px;
        border-radius: 5px;
    }
    .validation-fail {
        background-color: #f8d7da;
        padding: 10px;
        border-radius: 5px;
    }
    </style>
    """, unsafe_allow_html=True)
    
    st.title("🧠 AIG SME Toolkit - Enhanced")
    st.markdown("**Transparent High-Order Item Generation with D&R + Cognitive Misconception Mapping (CMM)**")
    
    # Sidebar - Configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        openai_key = st.text_input("OpenAI API Key", type="password", key="toolkit_openai_key",
                                   autocomplete="off", help="For OpenAI models only.").strip()
        claude_key = st.text_input("Claude API Key", type="password", key="toolkit_claude_key",
                                   autocomplete="off", help="For Anthropic models only.").strip()
        st.button("Clear session keys", key="toolkit_clear_keys", on_click=_clear_keys)
        st.caption("Keys go to the app server for this session. Use a trusted host.")
        st.divider()
        st.subheader("Model Settings")
        selected = st.radio("Active provider", ["OpenAI", "Claude"], horizontal=True,
                            key="toolkit_provider")
        catalog = Path(__file__).resolve().parent / "item dev" / "model_options.json"
        models = json.loads(catalog.read_text(encoding="utf-8"))
        openai_model = st.selectbox("OpenAI model", models["openai"] + [
            "gpt-5.3-chat-latest", "o3", "o3-mini", "o4-mini"
        ], key="toolkit_openai_model")
        claude_model = st.selectbox("Claude model", models["anthropic"], key="toolkit_claude_model")
        use_claude = selected == "Claude"
        model = claude_model if use_claude else openai_model
        cross_review = st.checkbox(
            "Cross-model review", key="toolkit_cross_review", on_change=_invalidate_reviews,
            help="Use the active provider for authoring and the other provider for review. Both API keys are required.")
        reviewer_name = ("OpenAI" if use_claude else "Claude") if cross_review else selected
        review_model = (openai_model if use_claude else claude_model) if cross_review else model
        st.caption(f"Encoding, drafting and rationales · {selected} ({model})")
        st.caption(f"Review · {reviewer_name} ({review_model})")
        if cross_review:
            st.info("Uses both APIs. Mode B sends the original item, including any key, and its "
                    "decomposition to the reviewer. Mode A/C sends the selected component and "
                    "domain when you click Validate. Reference sharing is optional.")
        review_sources = not cross_review or st.checkbox(
            "Share retrieved reference text with the reviewer for Mode A/C",
            key=f"toolkit_review_sources_{selected}", on_change=_invalidate_reviews,
            help="May include full reference text if retrieval has no index. Enable only for authorized material.")
        review_route = (selected, model, reviewer_name, review_model, review_sources)
        if st.session_state.get("toolkit_review_route") != review_route:
            _invalidate_reviews()
            st.session_state.toolkit_review_route = review_route
        temperature = 1.0
        st.session_state["_reasoning_effort"] = None
        if (cross_review or not use_claude) and openai_model.startswith(("gpt-5", "gpt-6")):
            st.session_state["_reasoning_effort"] = st.select_slider(
                "Reasoning Effort", options=["low", "medium", "high"], value="medium")
        st.caption(f"Active model · {model}. Availability depends on your API account.")
        if use_claude:
            st.caption("Claude uses local keyword search. Only matched source excerpts accompany the task.")
        else:
            st.caption("Adding sources sends their text to OpenAI for embeddings.")
        # Separate each provider's references without discarding work on a switch.
        library = st.session_state.setdefault("toolkit_sources_by_provider", {})
        materials, vectors = library.setdefault(selected, ([], []))
        st.session_state.source_materials = materials
        st.session_state.vector_index = vectors
        keys = {"OpenAI": openai_key, "Claude": claude_key}
        provider = _provider_for(selected, keys[selected])
        reviewer = _provider_for(reviewer_name, keys[reviewer_name]) if cross_review else provider
        client = provider if use_claude else provider.client

    # Initialize session state
    if 'item_data' not in st.session_state:
        st.session_state.item_data = None
    if 'finalized_items' not in st.session_state:
        st.session_state.finalized_items = []
    if 'validations' not in st.session_state:
        st.session_state.validations = {}
    
    # Create tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📚 Source Materials", 
        "🔍 Mode B: Item Decomposition", 
        "🎯 Mode A/C: Item Generation", 
        "🧩 Legacy Reasoning View", 
        "📦 Finalized Items"
    ])
    
    # ============================================================
    # TAB 1: Source Materials
    # ============================================================
    with tab1:
        st.header("📚 Import Domain Knowledge Sources")
        st.markdown("Upload reference materials to validate item content against authoritative sources.")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📄 Upload Files")
            uploaded_files = st.file_uploader(
                "Upload PDF or Text files",
                type=["pdf", "txt"],
                accept_multiple_files=True,
                help="Upload textbooks, guidelines, or reference materials"
            )
            
            if uploaded_files:
                if st.button("➕ Add Uploaded Files"):
                    for file in uploaded_files:
                        content = process_uploaded_file(file)
                        st.session_state.source_materials.append({
                            'type': 'file',
                            'name': file.name,
                            'content': content, # Keep full text
                            'timestamp': datetime.now().isoformat()
                        })
                        _index_source(client, content, file.name)
                    st.success(f"Added {len(uploaded_files)} file(s)")
                    st.rerun()
        
        with col2:
            st.subheader("✍️ Paste Text")
            pasted_text = st.text_area(
                "Paste reference text",
                height=200,
                placeholder="Paste guidelines, protocols, or relevant content..."
            )
            
            source_name = st.text_input("Source name", placeholder="e.g., AHA Guidelines 2024")
            
            if st.button("➕ Add Pasted Text"):
                if pasted_text.strip() and source_name.strip():
                    st.session_state.source_materials.append({
                        'type': 'pasted',
                        'name': source_name,
                        'content': pasted_text,  # Keep full text
                        'timestamp': datetime.now().isoformat()
                    })
                    _index_source(client, pasted_text, source_name)
                    st.success("Source added.")
                    st.rerun()
        
        # Display sources
        if st.session_state.source_materials:
            st.divider()
            st.subheader(f"📋 Loaded Sources ({len(st.session_state.source_materials)})")
            
            for i, source in enumerate(st.session_state.source_materials):
                with st.expander(f"{source['type'].upper()}: {source['name']}"):
                    st.text(source['content'][:500] + "..." if len(source['content']) > 500 else source['content'])
                    if st.button(f"🗑️ Remove", key=f"remove_{i}"):
                        st.session_state.source_materials.pop(i)
                        st.session_state.vector_index[:] = [
                            entry for entry in st.session_state.vector_index if entry["source"] != source["name"]
                        ]
                        st.rerun()
        else:
            st.info("No sources loaded. Items will be validated against LLM's general knowledge only.")
    
    # ============================================================
    # TAB 2: Mode B - Item Decomposition
    # ============================================================
    with tab2:
        st.header("🔍 Mode B: Item Decomposition")
        st.caption(f"{selected} encodes → {reviewer_name} checks the encoding against the original → "
                   f"{selected} drafts rationales. The reviewer sees the original answer key if supplied.")
        st.caption("The SME makes the final decision. Model scores describe feature agreement, not empirical validity.")
        
        
        col1, col2 = st.columns([1, 1])
        with col1:
            dec_domain = st.text_input("Domain for Decomposition", value="Internal Medicine", key="dec_domain")
            dec_cog_level = st.selectbox("Assumed Cognitive Level", ["Remember", "Understand", "Apply", "Analyze", "Evaluate", "Create"], index=3, key="dec_cog")
        
        dec_item_text = st.text_area(
            "Paste Existing Item (Stem, Question, Options, Key)",
            height=200,
            placeholder="A 65-year-old patient presents with...\nWhat is the BEST next step?\nA. ...\nB. ...\nKey: A"
        )
        
        if st.button("🚀 Deconstruct & Validate Item", type="primary", use_container_width=True):
            if not dec_item_text.strip():
                st.warning("Please paste an item to decompose.")
            else:
                combined_sources = _source_context(client, dec_item_text)
                with st.spinner(f"Encoding with {selected} · {model}…"):
                    encoder_out = run_encoder_agent(provider, dec_item_text, dec_domain, dec_cog_level, model, temperature)
                
                if encoder_out:
                    st.success("Encoder completed.")
                    with st.expander("🧩 View Encoder Output (Cognitive & Content Features)", expanded=True):
                        st.json(encoder_out.model_dump())
                        
                    with st.spinner(f"Reviewing with {reviewer_name} · {review_model}…"):
                        decoder_out = run_decoder_agent(reviewer, encoder_out, dec_item_text, review_model, temperature)
                    
                    if decoder_out is None:
                        st.warning("Review incomplete. No substitute reviewer was used. Rationales were skipped.")
                        st.stop()
                    verdict = decoder_out.validation_status
                    if verdict == "PASS":
                        st.success(f"{reviewer_name} · {review_model} · PASS — pending SME review.")
                    else:
                        st.warning(f"{reviewer_name} · {review_model} · {verdict} — resolve flagged features before use.")
                    with st.expander("📊 View Decoder Output (Match Scoring & Validation)", expanded=True):
                        st.json(decoder_out.model_dump())
                    
                    with st.spinner(f"Drafting rationales with {selected} · {model}…"):
                        rationale_out = run_rationale_agent(provider, encoder_out, dec_item_text, combined_sources, model, temperature)
                        
                    if rationale_out:
                        st.caption("Draft rationales for SME review.")
                        with st.expander("📝 View Rationales", expanded=True):
                            st.json(rationale_out.model_dump())
                            
                    # Log to DB
                    if encoder_out and decoder_out and rationale_out:
                        req_id = str(uuid.uuid4())
                        item_id = str(uuid.uuid4())
                        try:
                            conn = sqlite3.connect("aig_platform.db")
                            c = conn.cursor()
                            c.execute("INSERT INTO authoring_requests (id, mode, domain, target_cognitive_level) VALUES (?, ?, ?, ?)", 
                                      (req_id, "Mode B", dec_domain, dec_cog_level))
                            c.execute("INSERT INTO items (id, request_id, stem, status) VALUES (?, ?, ?, ?)",
                                      (item_id, req_id, dec_item_text, "DECOMPOSED"))
                            for step, owner, model_id in [
                                ("Encoder", provider, model), ("Decoder", reviewer, review_model),
                                ("Rationale", provider, model),
                            ]:
                                c.execute("INSERT INTO agent_runs (id, request_id, agent_type, model_provider, model_name) VALUES (?, ?, ?, ?, ?)",
                                          (str(uuid.uuid4()), req_id, step, owner.name, model_id))
                            conn.commit()
                            conn.close()
                        except Exception as e:
                            st.error(f"Failed to log to database: {e}")

    # ============================================================
    # TAB 3: Mode A/C - Item Generation
    # ============================================================
    with tab3:
        def get_current_context(query: str) -> str:
            return _source_context(client, query)

        st.header("🎯 Mode A/C: Item Generation Pipeline")
        st.caption(f"{selected} drafts the item. Each Validate button sends one component to "
                   f"{reviewer_name} · {review_model}.")
        if not review_sources:
            st.caption("Component reviews exclude reference text.")
        
        col1, col2 = st.columns(2)
        with col1:
            domain = st.text_input("Domain", value="Internal Medicine", key="gen_dom")
            cognitive_level = st.selectbox(
                "Target Cognitive Level",
                ["Remember", "Understand", "Apply", "Analyze", "Evaluate", "Create"],
                index=3
            )
        with col2:
            subtopic = st.text_input("Subtopic", value="Acute Coronary Syndrome")
            num_options = st.number_input(
                "Number of Options (including correct answer)",
                min_value=5,
                max_value=8,
                value=5,
                step=1,
                help="Total options to generate (5-8)"
            )
        
        seed_scenario = st.text_area("Seed Scenario (Optional)", height=100, 
            placeholder="Provide context or clinical situation to guide generation...")
        
        # Sample item template
        sample_item_template = st.text_area(
            "Sample Item(s) for Template (Optional)",
            height=200,
            placeholder="""Provide one or more example items to use as a template. The LLM will analyze their structure and cognitive approach.

Example format:
Stem: A 65-year-old patient presents with chest pain...
Question: What is the most appropriate initial action?
Options:
A. Obtain ECG immediately (CORRECT)
B. Schedule stress test
C. Reassure and discharge
...

This helps the LLM understand your preferred item format and cognitive complexity.""",
            help="Paste example items to guide the generation. The LLM will use these as templates for structure and cognitive level."
        )
        
        # Generate initial item
        correct_answer_input = st.text_input("Correct answer (optional - LLM will suggest one):", key="correct_answer_input")
        
        if st.button("🚀 Generate Item (Stem + Question + Options)", type="primary", use_container_width=True):
            with st.spinner(f"Generating item with {num_options} options (Encoder -> Distractor)..."):
                query = f"{domain} {subtopic} {seed_scenario}"
                combined_sources = get_current_context(query)
                
                # Phase 1: Stem Generation
                stem_result = generate_stem_with_reasoning(
                    client, domain, subtopic, cognitive_level, combined_sources, sample_item_template, model, temperature
                )
                
                if stem_result:
                    # Phase 2: Question Generation
                    question_result = generate_question_with_reasoning(
                        client, stem_result['stem'], cognitive_level, combined_sources, sample_item_template, model, temperature
                    )
                    
                    if question_result:
                        # Phase 3: Distractor Agent Pipeline
                        with st.spinner("Running Distractor Agent..."):
                            options_result = run_distractor_agent(
                                provider, stem_result['stem'], question_result['question'],
                                num_options, combined_sources, sample_item_template, model, temperature
                            )
                        
                        if options_result:
                            # Convert structured output to UI format
                            mapped_options = []
                            for opt in options_result.options:
                                mapped_options.append({
                                    "text": opt.text,
                                    "is_likely_correct": opt.is_correct,
                                    "shared_features": opt.shared_features,
                                    "violated_feature": opt.violated_feature,
                                    "cmm_reasoning": opt.misconception_mapped,  # mapped to keep UI logic intact
                                    "clinical_reasoning": opt.misconception_mapped # mapped to keep UI logic intact
                                })

                            _invalidate_reviews()
                            st.session_state.item_data = {
                                'stem': stem_result['stem'],
                                'stem_reasoning': stem_result['deconstruct_reasoning'],
                                'question': question_result['question'],
                                'question_reasoning': question_result['reconstruct_reasoning'],
                                'key_features': options_result.key_features,
                                'feature_explanations': options_result.feature_explanations,
                                'options': mapped_options,
                                'domain': domain,
                                'subtopic': subtopic,
                                'cognitive_level': cognitive_level,
                                'num_options': num_options
                            }
                            st.success(f"✅ Item generated with {num_options} options! Review and select the correct answer.")
                            st.rerun()
        
        # Edit existing item
        if st.session_state.item_data:
            st.divider()
            st.header("✏️ Edit Item Components")
            
            item = st.session_state.item_data
            
            # STEM Section
            st.subheader("📝 Clinical Scenario (Stem)")
            col1, col2, col3 = st.columns([6, 1, 1])
            with col1:
                edited_stem = st.text_area("Stem", value=item.get('stem', ''), height=150, key="stem_edit", on_change=_invalidate_reviews)
            with col2:
                if st.button("🔄 Regen", key="regen_stem"):
                    with st.spinner("Regenerating stem..."):
                        query = f"{item['domain']} {item['subtopic']}"
                        stem_result = generate_stem_with_reasoning(
                            client, item['domain'], item['subtopic'], 
                            item['cognitive_level'], get_current_context(query), model=model, temperature=temperature
                        )
                        if stem_result:
                            _invalidate_reviews()
                            st.session_state.item_data['stem'] = stem_result['stem']
                            st.session_state.item_data['stem_reasoning'] = stem_result['deconstruct_reasoning']
                            st.rerun()
            with col3:
                if st.button("✓ Validate", key="val_stem"):
                    with st.spinner("Validating..."):
                        st.session_state.validations.pop('stem', None)
                        val_result = _review_component(
                            reviewer, review_model, "Clinical Scenario", edited_stem, item['domain'],
                            get_current_context(edited_stem) if review_sources else ""
                        )
                        if val_result:
                            st.session_state.validations['stem'] = val_result
                            st.rerun()
            
            # Show stem reasoning
            with st.expander("🧩 View Deconstruct & Reconstruct Reasoning for Stem"):
                reasoning = item.get('stem_reasoning', {})
                if reasoning:
                    st.markdown("**🎯 Cognitive Operations Required:**")
                    for op in reasoning.get('cognitive_operations', []):
                        st.write(f"• {op}")
                    
                    st.markdown(f"**🔢 Reasoning Steps:** {reasoning.get('reasoning_steps', 'N/A')}")
                    
                    st.markdown("**💡 Why This Cognitive Level?**")
                    st.info(reasoning.get('why_this_level', 'N/A'))
                    
                    st.markdown("**📚 Content Concepts:**")
                    for concept in reasoning.get('content_concepts', []):
                        st.write(f"• {concept}")
                    
                    st.markdown("**🔗 Concept Relationships:**")
                    st.write(reasoning.get('concept_relationships', 'N/A'))
                    
                    if reasoning.get('source_alignment'):
                        st.markdown("**📖 Source Alignment:**")
                        st.success(reasoning.get('source_alignment'))
            
            if 'stem' in st.session_state.validations:
                st.caption(f"Reviewed by {reviewer_name} · {review_model}")
                val = st.session_state.validations['stem']
                is_pass = val.get('validation_status') == 'PASS'
                st.markdown(f"<div class='{'validation-pass' if is_pass else 'validation-fail'}'>", unsafe_allow_html=True)
                st.markdown(f"**Validation Status:** {val.get('validation_status')}")
                st.markdown(f"**Accuracy:** {val.get('content_accuracy')}")
                if val.get('recommendations'):
                    st.markdown("**Recommendations:**")
                    for rec in val['recommendations']:
                        st.write(f"- {rec}")
                st.markdown("</div>", unsafe_allow_html=True)
            
            st.divider()
            
            # QUESTION Section
            st.subheader("❓ Question")
            col1, col2, col3 = st.columns([6, 1, 1])
            with col1:
                edited_question = st.text_area("Question", value=item.get('question', ''), height=80, key="question_edit", on_change=_invalidate_reviews)
            with col2:
                if st.button("🔄 Regen", key="regen_q"):
                    with st.spinner("Regenerating question..."):
                        q_result = generate_question_with_reasoning(
                            client, edited_stem, item['cognitive_level'], 
                            get_current_context(edited_stem), model=model, temperature=temperature
                        )
                        if q_result:
                            _invalidate_reviews()
                            st.session_state.item_data['question'] = q_result['question']
                            st.session_state.item_data['question_reasoning'] = q_result['reconstruct_reasoning']
                            st.rerun()
            with col3:
                if st.button("✓ Validate", key="val_q"):
                    with st.spinner("Validating..."):
                        st.session_state.validations.pop('question', None)
                        val_result = _review_component(
                            reviewer, review_model, "Question", edited_question, item['domain'],
                            get_current_context(edited_question) if review_sources else ""
                        )
                        if val_result:
                            st.session_state.validations['question'] = val_result
                            st.rerun()
            
            # Show question reasoning
            with st.expander("🧩 View Deconstruct & Reconstruct Reasoning for Question"):
                reasoning = item.get('question_reasoning', {})
                if reasoning:
                    st.markdown("**🎯 Target Mental Operation:**")
                    st.info(reasoning.get('target_operation', 'N/A'))
                    
                    st.markdown("**✅ Why This Question is Appropriate:**")
                    st.write(reasoning.get('why_appropriate', 'N/A'))
                    
                    st.markdown("**🔗 Connection to Scenario:**")
                    st.write(reasoning.get('stem_connection', 'N/A'))
                    
            if 'question' in st.session_state.validations:
                st.caption(f"Reviewed by {reviewer_name} · {review_model}")
                val = st.session_state.validations['question']
                is_pass = val.get('validation_status') == 'PASS'
                st.markdown(f"<div class='{'validation-pass' if is_pass else 'validation-fail'}'>", unsafe_allow_html=True)
                st.markdown(f"**Validation Status:** {val.get('validation_status')} | **Accuracy:** {val.get('content_accuracy')}")
                st.markdown("</div>", unsafe_allow_html=True)
            
            st.divider()
            
            # OPTIONS Section
            st.subheader(f"🎯 All Options ({len(item.get('options', []))} Total)")
            
            if 'options' in item and item['options']:
                # Initialize selection states if not exists
                if 'selected_correct' not in st.session_state:
                    # Find LLM's suggested correct answer
                    suggested_idx = next((i for i, opt in enumerate(item['options']) if opt.get('is_likely_correct')), 0)
                    st.session_state.selected_correct = suggested_idx
                
                if 'selected_options' not in st.session_state:
                    # By default, select all options for inclusion
                    st.session_state.selected_options = set(range(len(item['options'])))
                
                st.info(f"ℹ️ **🔘 = Mark as CORRECT | ☑️ = Include in final item**")
                
                # Display all options
                for i, opt in enumerate(item['options']):
                    option_label = chr(65 + i)  # A, B, C, D, E, F, G, H, I, J, K
                    is_selected_correct = (i == st.session_state.selected_correct)
                    is_included = i in st.session_state.selected_options
                    
                    # Create columns for correct button, include checkbox, content, and action buttons
                    col_correct, col_include, col_content, col_regen, col_validate = st.columns([0.5, 0.5, 4.5, 0.8, 0.8])
                    
                    with col_correct:
                        st.write("")  # Spacer
                        st.write("")  # Spacer
                        # Button to mark as correct answer
                        if st.button("⚪" if not is_selected_correct else "🔘", key=f"select_{i}", help="Mark as correct answer"):
                            st.session_state.selected_correct = i
                            # Auto-include if marked as correct
                            st.session_state.selected_options.add(i)
                            st.rerun()
                    
                    with col_include:
                        st.write("")  # Spacer
                        st.write("")  # Spacer
                        # Checkbox to include/exclude option
                        include_label = "☑️" if is_included else "☐"
                        if st.button(include_label, key=f"include_{i}", help="Include/exclude this option"):
                            if i in st.session_state.selected_options:
                                # Don't allow excluding the correct answer
                                if i == st.session_state.selected_correct:
                                    st.error("Cannot exclude the correct answer!")
                                else:
                                    st.session_state.selected_options.remove(i)
                                    st.rerun()
                            else:
                                st.session_state.selected_options.add(i)
                                st.rerun()
                    
                    with col_content:
                        # Mark the selected correct answer and inclusion status
                        prefix = "✅ **CORRECT** - " if is_selected_correct else ""
                        llm_suggestion = " 🤖 (LLM suggested)" if opt.get('is_likely_correct') else ""
                        excluded_marker = " ❌ (EXCLUDED)" if not is_included else ""
                        st.markdown(f"**{prefix}Option {option_label}**{llm_suggestion}{excluded_marker}")
                        
                        opt['text'] = st.text_area(
                            f"Option {option_label}", 
                            value=opt['text'], 
                            height=80, 
                            key=f"opt_{i}", on_change=_invalidate_reviews,
                            label_visibility="collapsed",
                            disabled=not is_included  # Disable editing if excluded
                        )
                    
                    with col_regen:
                        st.write("")  # Spacer
                        st.write("")  # Spacer
                        if st.button("🔄", key=f"regen_opt_{i}", help="Regenerate this option"):
                            with st.spinner(f"Regenerating option {option_label}..."):
                                existing = [o['text'] for j, o in enumerate(item['options']) if j != i]
                                new_opt = regenerate_single_option(
                                    provider, item['stem'], item['question'], 
                                    existing, item['key_features'], 
                                    get_current_context(item['stem']), model=model, temperature=temperature
                                )
                                if new_opt:
                                    _invalidate_reviews()
                                    mapped_opt = {
                                        "text": new_opt.text,
                                        "is_likely_correct": new_opt.is_correct,
                                        "shared_features": new_opt.shared_features,
                                        "violated_feature": new_opt.violated_feature,
                                        "cmm_reasoning": new_opt.misconception_mapped,
                                        "clinical_reasoning": new_opt.misconception_mapped
                                    }
                                    st.session_state.item_data['options'][i] = mapped_opt
                                    st.rerun()
                    
                    with col_validate:
                        st.write("")  # Spacer
                        st.write("")  # Spacer
                        if st.button("✓", key=f"val_opt_{i}", help="Validate against sources"):
                            with st.spinner("Validating..."):
                                st.session_state.validations.pop(f'opt_{i}', None)
                                val_result = _review_component(
                                    reviewer, review_model, f"Option {option_label}", opt['text'], item['domain'],
                                    get_current_context(opt['text']) if review_sources else ""
                                )
                                if val_result:
                                    st.session_state.validations[f'opt_{i}'] = val_result
                                    st.rerun()
                    
                    # Show CMM reasoning
                    with st.expander(f"🔍 Cognitive Misconception Mapping (CMM) Reasoning - Option {option_label}"):
                        if opt.get('is_likely_correct'):
                            st.success("🎯 **LLM suggests this as the likely CORRECT answer**")
                        st.write(f"**Shared Features (Plausibility):** {', '.join(opt.get('shared_features', []))}")
                        st.write(f"**Violated Feature:** {opt.get('violated_feature', 'None')}")
                        st.write(f"**CMM Reasoning:** {opt.get('cmm_reasoning', 'N/A')}")
                        st.write(f"**Clinical Reasoning:** {opt.get('clinical_reasoning', 'N/A')}")
                    
                    # Show validation
                    if f'opt_{i}' in st.session_state.validations:
                        st.caption(f"Reviewed by {reviewer_name} · {review_model}")
                        val = st.session_state.validations[f'opt_{i}']
                        status_class = "validation-pass" if val['validation_status'] == "PASS" else "validation-fail"
                        with col_content:
                            st.markdown(f'<div class="{status_class}">Validation: {val["validation_status"]}</div>', unsafe_allow_html=True)
                            if val['source_alignment'].get('source_quote'):
                                st.info(f"**Source:** {val['source_alignment']['source_quote'][:200]}...")
                
                # Summary of selection
                st.divider()
                selected_opt = item['options'][st.session_state.selected_correct]
                included_count = len(st.session_state.selected_options)
                st.success(f"✅ **Selected Correct Answer:** Option {chr(65 + st.session_state.selected_correct)} - {selected_opt['text'][:100]}...")
                st.info(f"📊 **Included Options:** {included_count} of {len(item['options'])} options will be in the final item")
                
                # Show key features
                with st.expander("🔑 View Key Features (What makes an answer correct)"):
                    st.markdown("**Critical features that the correct answer must possess:**")
                    st.markdown("")  # Spacing
                    
                    key_features = item.get('key_features', [])
                    feature_explanations = item.get('feature_explanations', {})
                    
                    if key_features:
                        for idx, feat in enumerate(key_features, 1):
                            explain = feature_explanations.get(feat, "")
                            
                            # Display each feature with icon and explanation
                            st.markdown(f"**{idx}. ✓ {feat.title().replace('-', ' ').replace('_', ' ')}**")
                            if explain:
                                st.info(f"💡 {explain}")
                            else:
                                st.caption("(No explanation provided)")
                            st.markdown("")  # Spacing between features
                    else:
                        st.warning("No key features defined yet.")
            else:
                st.warning("No options generated yet. Generate an item first.")
            
            # Finalize
            st.divider()
            if st.button("✅ Finalize Item", type="primary", use_container_width=True):
                if 'options' not in item or not item['options']:
                    st.error("⚠️ No options to finalize. Generate an item first.")
                elif len(st.session_state.selected_options) < 2:
                    st.error("⚠️ Please include at least 2 options (1 correct + 1 distractor).")
                else:
                    correct_idx = st.session_state.get('selected_correct', 0)
                    # Filter to only included options and renumber them
                    included_indices = sorted(list(st.session_state.selected_options))
                    included_options = [item['options'][i] for i in included_indices]
                    # Find new index of correct answer in filtered list
                    new_correct_idx = included_indices.index(correct_idx)
                    
                    finalized = {
                        'item_id': str(uuid.uuid4()),
                        'timestamp': datetime.now().isoformat(),
                        'domain': item['domain'],
                        'subtopic': item['subtopic'],
                        'cognitive_level': item['cognitive_level'],
                        'stem': edited_stem,
                        'stem_reasoning': item.get('stem_reasoning', {}),
                        'question': edited_question,
                        'question_reasoning': item.get('question_reasoning', {}),
                        'options': included_options,
                        'correct_index': new_correct_idx,
                        'correct_answer': item['options'][correct_idx]['text'],
                        'key_features': item.get('key_features', []),
                        'feature_explanations': item.get('feature_explanations', {}),
                        'validations': st.session_state.validations,
                        'sources_used': [s['name'] for s in st.session_state.source_materials]
                    }
                    st.session_state.finalized_items.append(finalized)
                    
                    # Log to DB
                    req_id = str(uuid.uuid4())
                    try:
                        conn = sqlite3.connect("aig_platform.db")
                        c = conn.cursor()
                        # Log generation request
                        c.execute("INSERT INTO authoring_requests (id, mode, domain, target_cognitive_level) VALUES (?, ?, ?, ?)", 
                                  (req_id, "Mode A/C", item['domain'], item['cognitive_level']))
                        # Log finalized item
                        c.execute("INSERT INTO items (id, request_id, stem, question, status) VALUES (?, ?, ?, ?, ?)",
                                  (finalized['item_id'], req_id, edited_stem, edited_question, "GENERATED"))
                        # Just log a general pipeline run for Distractor agent completion
                        c.execute("INSERT INTO agent_runs (id, request_id, agent_type, model_provider, model_name) VALUES (?, ?, ?, ?, ?)",
                                  (str(uuid.uuid4()), req_id, "Pipeline_Mode_A_C", provider.name, model))
                        conn.commit()
                        conn.close()
                        st.success(f"✅ Item finalized and saved to DB with {len(included_options)} options! Total: {len(st.session_state.finalized_items)}")
                    except Exception as e:
                        st.error(f"Failed to log finalized item to database: {e}")
                        
                    # Clear selections for next item
                    st.session_state.selected_correct = 0
                    st.session_state.selected_options = set()
    
    # ============================================================
    # TAB 4: Reasoning View
    # ============================================================
    with tab4:
        st.header("🔍 Modeling Approaches - Transparent Reasoning")
        
        if st.session_state.item_data:
            item = st.session_state.item_data
            
            st.subheader("1️⃣ Deconstruct & Reconstruct Method")
            st.markdown("**Rationale**: Creates cognitively isomorphic items by explicitly modeling mental operations and content integration required.")
            
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**🧩 Stem Deconstruction**")
                if 'stem_reasoning' in item:
                    reasoning = item['stem_reasoning']
                    
                    st.markdown("**🎯 Cognitive Operations:**")
                    for op in reasoning.get('cognitive_operations', []):
                        st.write(f"• {op}")
                    
                    st.markdown(f"**🔢 Steps:** {reasoning.get('reasoning_steps', 'N/A')}")
                    
                    st.markdown("**💡 Cognitive Level:**")
                    st.info(reasoning.get('why_this_level', 'N/A'))
                    
                    st.markdown("**📚 Content:**")
                    for concept in reasoning.get('content_concepts', []):
                        st.write(f"• {concept}")
                    
                    st.markdown("**🔗 Relationships:**")
                    st.caption(reasoning.get('concept_relationships', 'N/A'))
                else:
                    st.info("Generate stem to view reasoning")
            
            with col2:
                st.markdown("**🧩 Question Reconstruction**")
                if 'question_reasoning' in item:
                    reasoning = item['question_reasoning']
                    
                    st.markdown("**🎯 Target Operation:**")
                    st.info(reasoning.get('target_operation', 'N/A'))
                    
                    st.markdown("**✅ Appropriateness:**")
                    st.write(reasoning.get('why_appropriate', 'N/A'))
                    
                    st.markdown("**🔗 Scenario Connection:**")
                    # Backward-compatible key handling: older payloads use stem_connection.
                    st.caption(reasoning.get('scenario_connection') or reasoning.get('stem_connection', 'N/A'))
                else:
                    st.info("Generate question to view reasoning")
            
            st.divider()
            
            st.subheader("2️⃣ Cognitive Misconception Mapping (CMM)")
            st.markdown("**Rationale**: Creates plausible distractors by modeling overlapping feature sets - each distractor shares some (but not all) critical features with the correct answer.")
            
            st.markdown("**🔑 Correct Answer Key Features**")
            if 'key_features' in item:
                for feat in item['key_features']:
                    explain = item.get('feature_explanations', {}).get(feat, "")
                    st.write(f"- **{feat}**: {explain}")
            
            st.markdown("**🎭 Option Feature Analysis**")
            for i, opt in enumerate(item.get('options', [])):
                is_correct = (i == st.session_state.get('selected_correct', 0))
                label = "✅ CORRECT" if is_correct else "Distractor"
                with st.expander(f"{label} - Option {chr(65+i)}: {opt['text'][:50]}..."):
                    col1, col2 = st.columns(2)
                    with col1:
                        st.markdown("**✅ Shared Features (Plausibility)**")
                        for feat in opt.get('shared_features', []):
                            st.write(f"- {feat}")
                    with col2:
                        st.markdown("**❌ Violated Feature**")
                        violated = opt.get('violated_feature', 'None')
                        if violated == 'None' or violated == 'none':
                            st.success("No critical feature violated (likely correct)")
                        else:
                            st.error(violated)
                    
                    st.markdown("**💡 CMM Logic**")
                    st.info(opt.get('cmm_reasoning', 'N/A'))
                    
                    st.markdown("**🎯 Clinical Reasoning**")
                    st.write(opt.get('clinical_reasoning', 'N/A'))
        else:
            st.info("Generate an item in the 'Mode A/C: Item Generation' tab to view reasoning transparency.")
    
    # ============================================================
    # TAB 5: Finalized Items
    # ============================================================
    with tab5:
        st.header("📦 Finalized Items")
        
        # Initialize feedback storage if not exists
        if 'item_feedback' not in st.session_state:
            st.session_state.item_feedback = {}
        
        if st.session_state.finalized_items:
            st.write(f"**Total Items:** {len(st.session_state.finalized_items)}")
            
            for i, item in enumerate(st.session_state.finalized_items):
                with st.expander(f"📝 Item {i+1}: {item['subtopic']} ({item['cognitive_level']})", expanded=False):
                    # Header Information
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.write(f"**Item ID:** `{item['item_id'][:8]}...`")
                        st.write(f"**Domain:** {item['domain']}")
                    with col2:
                        st.write(f"**Subtopic:** {item['subtopic']}")
                        st.write(f"**Cognitive Level:** {item['cognitive_level']}")
                    with col3:
                        st.write(f"**Created:** {item['timestamp'][:10]}")
                        st.write(f"**Options:** {len(item['options'])}")
                    
                    st.divider()
                    
                    # Clinical Scenario (Stem)
                    st.markdown("### 📋 Clinical Scenario")
                    st.write(item['stem'])
                    
                    # D&R Reasoning for Stem
                    if 'stem_reasoning' in item and item['stem_reasoning']:
                        with st.expander("🧩 Deconstruct & Reconstruct Rationale - Stem"):
                            reasoning = item['stem_reasoning']
                            
                            st.markdown("**🎯 Cognitive Operations Required:**")
                            for op in reasoning.get('cognitive_operations', []):
                                st.write(f"- {op}")
                            
                            st.markdown(f"**🔢 Reasoning Steps:** {reasoning.get('reasoning_steps', 'N/A')}")
                            
                            st.markdown("**💡 Why This Cognitive Level?**")
                            st.info(reasoning.get('why_this_level', 'N/A'))
                            
                            st.markdown("**📚 Content Concepts:**")
                            for concept in reasoning.get('content_concepts', []):
                                st.write(f"- {concept}")
                            
                            st.markdown("**🔗 Concept Relationships:**")
                            st.write(reasoning.get('concept_relationships', 'N/A'))
                            
                            if reasoning.get('source_alignment'):
                                st.markdown("**📖 Source Alignment:**")
                                st.success(reasoning.get('source_alignment'))
                    
                    st.divider()
                    
                    # Question
                    st.markdown("### ❓ Question")
                    st.write(item['question'])
                    
                    # D&R Reasoning for Question
                    if 'question_reasoning' in item and item['question_reasoning']:
                        with st.expander("🧩 Deconstruct & Reconstruct Rationale - Question"):
                            reasoning = item['question_reasoning']
                            
                            st.markdown("**🎯 Target Mental Operation:**")
                            st.info(reasoning.get('target_operation', 'N/A'))
                            
                            st.markdown("**✅ Why This Question is Appropriate:**")
                            st.write(reasoning.get('why_appropriate', 'N/A'))
                            
                            st.markdown("**🔗 Connection to Scenario:**")
                            st.write(reasoning.get('stem_connection', 'N/A'))
                    
                    st.divider()
                    
                    # Options
                    st.markdown("### 🎯 Options")
                    
                    for opt_idx, opt in enumerate(item['options']):
                        is_correct = (opt_idx == item['correct_index'])
                        option_letter = chr(65 + opt_idx)
                        
                        if is_correct:
                            st.success(f"**✅ Option {option_letter} (CORRECT ANSWER)**")
                        else:
                            st.markdown(f"**Option {option_letter}**")
                        
                        st.write(opt['text'])
                        
                        # KFVD Reasoning
                        with st.expander(f"🔍 Cognitive Misconception Mapping (CMM) Analysis - Option {option_letter}"):
                            if is_correct:
                                st.markdown("**🎯 This is the CORRECT answer**")
                            
                            st.markdown("**✅ Features Present (Makes it Plausible):**")
                            for feat in opt.get('shared_features', []):
                                st.write(f"✓ {feat}")
                            
                            violated = opt.get('violated_feature', 'None')
                            if violated and violated.lower() != 'none':
                                st.markdown("**❌ Critical Feature Violated (Makes it Incorrect):**")
                                st.error(violated)
                            else:
                                st.markdown("**✅ All Critical Features Present:**")
                                st.success("No features violated - this is the correct answer")
                            
                            st.markdown("**💭 Clinical Reasoning:**")
                            st.info(opt.get('cmm_reasoning', 'N/A'))
                            
                            st.markdown("**🎓 What This Tests:**")
                            st.write(opt.get('clinical_reasoning', 'N/A'))
                    
                    st.divider()
                    
                    # Key Features Summary
                    st.markdown("### 🔑 Key Features (What Makes an Answer Correct)")
                    
                    if 'key_features' in item:
                        for feat in item['key_features']:
                            explanation = item.get('feature_explanations', {}).get(feat, '')
                            if explanation:
                                st.write(f"**{feat}:** {explanation}")
                            else:
                                st.write(f"- {feat}")
                    
                    st.divider()
                    
                    # Metadata
                    st.markdown("### 📊 Item Metadata")
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.markdown("**Sources Used:**")
                        if item['sources_used']:
                            for source in item['sources_used']:
                                st.write(f"- {source}")
                        else:
                            st.write("_No specific sources_")
                    
                    with col2:
                        st.markdown("**Validations Performed:**")
                        if item.get('validations'):
                            st.write(f"✓ {len(item['validations'])} components validated")
                        else:
                            st.write("_No validations recorded_")
                    
                    st.divider()
                    
                    # ======================================
                    # SME FEEDBACK FOR FINE-TUNING
                    # ======================================
                    st.markdown("### 📝 SME Feedback (for LLM Fine-Tuning)")
                    st.caption("Your feedback helps improve the AI model's item generation over time")
                    
                    # Initialize feedback for this item if not exists
                    item_id = item['item_id']
                    if item_id not in st.session_state.item_feedback:
                        st.session_state.item_feedback[item_id] = {
                            'rating': None,
                            'feedback_text': '',
                            'timestamp': None
                        }
                    
                    feedback_col1, feedback_col2 = st.columns([1, 4])
                    
                    with feedback_col1:
                        st.markdown("**Overall Quality:**")
                        
                        # Thumbs Up/Down buttons
                        thumb_col1, thumb_col2, thumb_col3 = st.columns(3)
                        
                        with thumb_col1:
                            current_rating = st.session_state.item_feedback[item_id]['rating']
                            thumbs_up_label = "👍" if current_rating != 'up' else "👍✓"
                            
                            if st.button(thumbs_up_label, key=f"thumbs_up_{i}", help="Good quality item"):
                                st.session_state.item_feedback[item_id]['rating'] = 'up'
                                st.session_state.item_feedback[item_id]['timestamp'] = datetime.now().isoformat()
                                st.rerun()
                        
                        with thumb_col2:
                            thumbs_down_label = "👎" if current_rating != 'down' else "👎✓"
                            
                            if st.button(thumbs_down_label, key=f"thumbs_down_{i}", help="Needs improvement"):
                                st.session_state.item_feedback[item_id]['rating'] = 'down'
                                st.session_state.item_feedback[item_id]['timestamp'] = datetime.now().isoformat()
                                st.rerun()
                        
                        with thumb_col3:
                            if current_rating:
                                if st.button("🔄", key=f"clear_rating_{i}", help="Clear rating"):
                                    st.session_state.item_feedback[item_id]['rating'] = None
                                    st.rerun()
                    
                    with feedback_col2:
                        st.markdown("**Detailed Feedback (Optional):**")
                        
                        feedback_text = st.text_area(
                            "What could be improved?",
                            value=st.session_state.item_feedback[item_id]['feedback_text'],
                            height=100,
                            key=f"feedback_text_{i}",
                            placeholder="E.g., 'Options are too similar', 'Stem lacks clinical context', 'Cognitive level mismatch', 'Distractor X is implausible'...",
                            label_visibility="collapsed"
                        )
                        
                        # Save feedback text when it changes
                        if feedback_text != st.session_state.item_feedback[item_id]['feedback_text']:
                            st.session_state.item_feedback[item_id]['feedback_text'] = feedback_text
                            st.session_state.item_feedback[item_id]['timestamp'] = datetime.now().isoformat()
                    
                    # Save feedback status to DB on button click
                    if current_rating or st.session_state.item_feedback[item_id]['feedback_text']:
                        # Give a button to officially submit feedback to the database
                        if st.button("💾 Save Feedback to Database", type="secondary", key=f"save_db_{i}"):
                            try:
                                conn = sqlite3.connect("aig_platform.db")
                                c = conn.cursor()
                                fb_id = str(uuid.uuid4())
                                rating_val = current_rating if current_rating else "neutral"
                                fb_text = st.session_state.item_feedback[item_id]['feedback_text']
                                c.execute("INSERT INTO item_feedback (id, item_id, rating, feedback_text) VALUES (?, ?, ?, ?)",
                                          (fb_id, item_id, rating_val, fb_text))
                                conn.commit()
                                conn.close()
                                st.success("✅ Feedback successfully logged to database for fine-tuning!")
                            except Exception as e:
                                st.error(f"Failed to log feedback to DB: {e}")
                            
                        rating_emoji = "👍" if current_rating == 'up' else "👎" if current_rating == 'down' else ""
                        st.info(f"Session Draft: {rating_emoji} Feedback captured locally • {st.session_state.item_feedback[item_id]['timestamp'][:16] if st.session_state.item_feedback[item_id]['timestamp'] else ''}")
            
            st.divider()
            
            # Fine-Tuning Methodology Info
            with st.expander("📚 How to Use Feedback for LLM Fine-Tuning & Continuous Improvement"):
                st.markdown("""
                ### 🎯 Fine-Tuning Methodology for Item Generation
                
                #### **What is Fine-Tuning?**
                Fine-tuning is the process of taking a pre-trained LLM (like GPT-4) and further training it on domain-specific examples 
                to improve its performance for specialized tasks—in this case, generating high-quality NCLEX-style items.
                
                #### **How SME Feedback Powers Continuous Improvement:**
                
                **1. Feedback Collection (This Tool)**
                - **👍 Thumbs Up**: Marks high-quality items as positive training examples
                - **👎 Thumbs Down**: Identifies items that need improvement
                - **Text Feedback**: Captures specific issues (e.g., "distractors too obvious", "stem lacks clinical realism")
                
                **2. Data Preparation for Fine-Tuning**
                - Export items with feedback ratings as training dataset
                - **Positive Examples** (👍): Used as "good" examples showing desired output
                - **Negative Examples** (👎): Either excluded or used with corrected versions
                - Structure data in OpenAI's fine-tuning format (JSONL):
                  ```json
                  {"messages": [
                    {"role": "system", "content": "You are an expert NCLEX item writer..."},
                    {"role": "user", "content": "Generate a stem for: Domain=Cardiology, Level=Analyze..."},
                    {"role": "assistant", "content": "A 68-year-old patient presents..."}
                  ]}
                  ```
                
                **3. Training Process**
                - Upload prepared dataset to OpenAI Fine-Tuning API
                - Model learns patterns from your approved items
                - Recommended: **50-100+ high-quality examples** per domain/cognitive level
                - Fine-tuned models can be versioned (v1, v2, v3...)
                
                **4. Iterative Improvement Cycle**
                ```
                Generate Items → SME Review → Collect Feedback → 
                Export Training Data → Fine-Tune Model → 
                Use Fine-Tuned Model → (Repeat)
                ```
                
                #### **Best Practices:**
                
                **Quality Over Quantity**
                - 50 excellent examples > 500 mediocre ones
                - Ensure approved items truly represent gold standard
                
                **Balanced Dataset**
                - Include diverse cognitive levels (Remember through Create)
                - Cover multiple domains and subtopics
                - Mix of stem types (acute, chronic, preventive, etc.)
                
                **Specific Feedback**
                - Instead of "bad item" → "Distractor B shares too many key features with correct answer"
                - Helps identify what to fix before using as training data
                
                **Version Control**
                - Track which model version generated each item
                - Compare performance across versions
                - Roll back if newer model performs worse
                
                #### **Using Feedback Data:**
                
                **Immediate Use (Manual)**
                - Review 👎 items to identify common failure patterns
                - Adjust prompts/instructions based on feedback themes
                - Regenerate poor items with refined guidance
                
                **Long-Term Use (Fine-Tuning)**
                - Accumulate 100+ rated items per specialty area
                - Export feedback dataset (see download buttons below)
                - Use OpenAI Fine-Tuning API or similar platforms
                - Deploy fine-tuned model back into this tool
                
                #### **Expected Improvements After Fine-Tuning:**
                - Better alignment with your institution's item writing style
                - Fewer implausible distractors
                - More clinically realistic scenarios
                - Improved cognitive level targeting
                - Reduced need for manual editing
                
                #### **Resources:**
                - [OpenAI Fine-Tuning Guide](https://platform.openai.com/docs/guides/fine-tuning)
                - [Best Practices for Fine-Tuning](https://platform.openai.com/docs/guides/fine-tuning/preparing-your-dataset)
                """)
            
            st.divider()
            
            # Download
            st.subheader("📥 Export Options")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                # Full JSON with reasoning
                json_data = json.dumps(st.session_state.finalized_items, indent=2, ensure_ascii=False)
                st.download_button(
                    "📥 Items + Reasoning",
                    data=json_data,
                    file_name=f"items_with_reasoning_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json",
                    use_container_width=True,
                    help="Download items with full D&R and KFVD reasoning"
                )
            
            with col2:
                # Items + Feedback for fine-tuning
                items_with_feedback = []
                for item in st.session_state.finalized_items:
                    item_copy = item.copy()
                    item_id = item['item_id']
                    if item_id in st.session_state.item_feedback:
                        item_copy['sme_feedback'] = st.session_state.item_feedback[item_id]
                    items_with_feedback.append(item_copy)
                
                feedback_json = json.dumps(items_with_feedback, indent=2, ensure_ascii=False)
                st.download_button(
                    "📥 Items + SME Feedback",
                    data=feedback_json,
                    file_name=f"items_with_feedback_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json",
                    use_container_width=True,
                    help="Download items with SME ratings and comments for fine-tuning"
                )
            
            with col3:
                # Training data format (JSONL for OpenAI)
                training_examples = []
                for item in st.session_state.finalized_items:
                    item_id = item['item_id']
                    feedback = st.session_state.item_feedback.get(item_id, {})
                    
                    # Only include items with positive feedback for training
                    if feedback.get('rating') == 'up':
                        # Format for fine-tuning: user prompt -> assistant response
                        training_examples.append({
                            "messages": [
                                {
                                    "role": "system",
                                    "content": "You are an expert NCLEX item writer using Deconstruct & Reconstruct and Cognitive Misconception Mapping (CMM)s."
                                },
                                {
                                    "role": "user",
                                    "content": f"Generate a complete NCLEX item:\nDomain: {item['domain']}\nSubtopic: {item['subtopic']}\nCognitive Level: {item['cognitive_level']}\nNumber of Options: {len(item['options'])}"
                                },
                                {
                                    "role": "assistant",
                                    "content": json.dumps({
                                        "stem": item['stem'],
                                        "question": item['question'],
                                        "options": item['options'],
                                        "correct_index": item['correct_index']
                                    }, ensure_ascii=False)
                                }
                            ]
                        })
                
                if training_examples:
                    training_jsonl = "\n".join([json.dumps(ex, ensure_ascii=False) for ex in training_examples])
                    st.download_button(
                        f"📥 Training Data ({len(training_examples)} 👍)",
                        data=training_jsonl,
                        file_name=f"finetuning_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl",
                        mime="application/jsonl",
                        use_container_width=True,
                        help="OpenAI fine-tuning format (only 👍 items)"
                    )
                else:
                    st.button(
                        "📥 Training Data (0 👍)",
                        disabled=True,
                        use_container_width=True,
                        help="No items with positive feedback yet"
                    )
            
            st.divider()
            
            # Summary Statistics
            col1, col2, col3, col4 = st.columns(4)
            
            total_items = len(st.session_state.finalized_items)
            thumbs_up = sum(1 for fid in st.session_state.item_feedback.values() if fid.get('rating') == 'up')
            thumbs_down = sum(1 for fid in st.session_state.item_feedback.values() if fid.get('rating') == 'down')
            with_comments = sum(1 for fid in st.session_state.item_feedback.values() if fid.get('feedback_text'))
            
            with col1:
                st.metric("Total Items", total_items)
            with col2:
                st.metric("👍 Approved", thumbs_up)
            with col3:
                st.metric("👎 Needs Work", thumbs_down)
            with col4:
                st.metric("💬 With Comments", with_comments)
            
            st.divider()
            
            # Clear button
            # Clear button
            if st.button("🗑️ Clear All Items & Feedback", type="secondary", use_container_width=True):
                st.session_state.finalized_items = []
                st.session_state.item_feedback = {}
                st.rerun()
        else:
            st.info("No finalized items yet. Create and finalize items in the 'Item Creation' tab.")
    
    # Footer
    st.divider()
    st.markdown("""
    **AIG SME Toolkit - Enhanced** | OpenAI and Anthropic Claude
    *Transparent reasoning with Deconstruct & Reconstruct + Cognitive Misconception Mapping (CMM)*
    """)

if __name__ == "__main__":
    main()
