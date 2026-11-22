"""Behavioral tests for deepagents-backed inner loop integration."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import logging
from pathlib import Path

import pytest

from fairifier.agents.document_parser import DocumentParserAgent
from fairifier.agents.json_generator import JSONGeneratorAgent
from fairifier.agents.knowledge_retriever import KnowledgeRetrieverAgent
from fairifier.agents import knowledge_retriever_llm_methods as kr_llm_methods
from fairifier.agents.response_models import DocumentInfoResponse, KnowledgeResponse
from fairifier.config import FAIRifierConfig, apply_budget_guardrails, config
from fairifier.models import MetadataField
from fairifier.utils.document_text import read_document_text


@dataclass
class StubTool:
    """Simple invoke-compatible tool stub."""

    name: str
    responder: callable

    def invoke(self, payload):
        return self.responder(payload)


@pytest.mark.anyio
@pytest.mark.parametrize("persist_working_text", [False, True])
async def test_document_parser_direct_mineru_fallback_excludes_chart_reconstruction(
    tmp_path, monkeypatch, persist_working_text,
):
    monkeypatch.setattr(config, "mineru_enabled", False)
    monkeypatch.setattr(config, "enable_deep_agents", False)
    agent = DocumentParserAgent()
    raw_path = tmp_path / "converted.md"
    native_table = "<table><tr><td>Reported duration</td><td>48 h</td></tr></table>"
    raw = (
        "# Incubation study\n\nThe experiment ended at 48 h.\n\n"
        + native_table
        + "\n\n![](images/chart.png)\n\nFigure 1. Recorded signal.\n\n"
        + "<details><summary>line chart</summary>\n"
        + "| Time (h) | Signal |\n| --- | --- |\n| 51 | 999.25 |\n</details>\n"
    )
    raw_path.write_text(raw, encoding="utf-8")
    agent.mineru_tool = StubTool("convert_document", lambda _: {
        "success": True,
        "markdown_text": raw,
        "markdown_path": str(raw_path),
        "output_dir": str(tmp_path),
        "images_dir": str(tmp_path / "images"),
        "method": "mineru",
    })
    captured = {}

    async def fake_extract(text, *_args, **_kwargs):
        captured["text"] = text
        return {
            "title": "Incubation study",
            "authors": ["A. Researcher"],
            "research_domain": "analytical chemistry",
        }

    monkeypatch.setattr(agent.llm_helper, "extract_document_info", fake_extract)
    state = {
        "document_path": str(tmp_path / "paper.pdf"),
        "document_content": None,
        "context": {},
        "confidence_scores": {},
        "errors": [],
    }
    if persist_working_text:
        state["output_dir"] = str(tmp_path / "run")

    result = await agent.execute(state)

    working = read_document_text(result)
    assert "999.25" not in working
    assert captured["text"] == working
    assert native_table in working and "Figure 1. Recorded signal." in working
    assert "unverified" in working.lower()
    conversion = result["document_conversion"]
    evidence = conversion["source_evidence"]
    assert conversion["markdown_path"] == str(raw_path)
    assert evidence["raw_markdown_path"] == str(raw_path)
    assert evidence["raw_markdown_sha256"] == hashlib.sha256(raw_path.read_bytes()).hexdigest()
    assert raw_path.read_text(encoding="utf-8") == raw
    region = evidence["derived_regions"][0]
    assert "999.25" in raw[region["raw_start"]:region["raw_end"]]
    if persist_working_text:
        assert Path(result["document_text_path"]) != raw_path
        assert conversion["working_text_path"] == result["document_text_path"]
    else:
        assert result.get("document_text_path") is None
        assert result["document_content"] == working


@pytest.mark.anyio
async def test_document_parser_uses_deep_response_without_fallback(monkeypatch):
    agent = DocumentParserAgent()

    async def fail_extract(*args, **kwargs):
        raise AssertionError("fallback extractor should not be called")

    async def fake_invoke(*args, **kwargs):
        return DocumentInfoResponse(
            document_type="research_paper",
            title="Earthworm response to nanomaterials",
            authors=["A. Researcher"],
            research_domain="ecotoxicology",
            keywords=["earthworm", "nanotoxicology"],
            methodology="RNA-seq",
            confidence=0.91,
        )

    monkeypatch.setattr(agent.llm_helper, "extract_document_info", fail_extract)
    monkeypatch.setattr(agent, "_build_dp_inner_agent", lambda *args, **kwargs: object())
    monkeypatch.setattr(agent, "_invoke_react_agent", fake_invoke)

    state = {
        "document_path": "examples/inputs/earthworm_4n_paper_bioRxiv.pdf",
        "document_content": "Title: Earthworm response to nanomaterials\nMethods: RNA-seq...",
        "document_conversion": {},
        "context": {},
        "agent_guidance": {},
        "confidence_scores": {},
        "errors": [],
    }

    result = await agent.execute(state)

    assert result["document_info"]["document_type"] == "research_paper"
    assert result["document_info"]["title"] == "Earthworm response to nanomaterials"
    assert result["evidence_packets"]
    assert result["evidence_packets"][0]["field_candidate"]
    assert result["confidence_scores"]["document_parsing"] > 0


@pytest.mark.anyio
async def test_document_parser_falls_back_when_deep_result_is_too_sparse(monkeypatch):
    agent = DocumentParserAgent()

    async def fallback_extract(*args, **kwargs):
        return {
            "document_type": "research_paper",
            "title": "Fallback title",
            "authors": ["Fallback Author"],
            "research_domain": "genomics",
        }

    async def fake_invoke(*args, **kwargs):
        return DocumentInfoResponse(document_type="research_paper", confidence=0.2)

    monkeypatch.setattr(agent.llm_helper, "extract_document_info", fallback_extract)
    monkeypatch.setattr(agent, "_build_dp_inner_agent", lambda *args, **kwargs: object())
    monkeypatch.setattr(agent, "_invoke_react_agent", fake_invoke)

    state = {
        "document_path": "examples/inputs/earthworm_4n_paper_bioRxiv.pdf",
        "document_content": "Short test document",
        "document_conversion": {},
        "context": {},
        "agent_guidance": {},
        "confidence_scores": {},
        "errors": [],
    }

    result = await agent.execute(state)

    assert result["document_info"]["title"] == "Fallback title"
    assert result["document_info"]["research_domain"] == "genomics"
    assert result["evidence_packets"]


@pytest.mark.anyio
async def test_document_parser_disables_external_tools_for_bundle_metadata_table(
    monkeypatch,
):
    agent = DocumentParserAgent()
    captured = {}

    async def fail_extract(*args, **kwargs):
        raise AssertionError("fallback extractor should not be called")

    async def fake_invoke(*args, **kwargs):
        return DocumentInfoResponse(
            document_type="supplementary metadata table",
            research_domain="transcriptomics",
            methodology="RNA-seq sample table",
            variables=["sample identifier"],
            confidence=0.85,
        )

    def fake_build(*args, **kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(agent.llm_helper, "extract_document_info", fail_extract)
    monkeypatch.setattr(agent, "_build_dp_inner_agent", fake_build)
    monkeypatch.setattr(agent, "_invoke_react_agent", fake_invoke)

    result = await agent.execute(
        {
            "document_path": "/bundle::samples.xlsx",
            "document_content": "sample identifier\torganism\nS1\tArabidopsis thaliana",
            "document_conversion": {},
            "context": {
                "current_source_role": "metadata_table",
                "current_source_content_type": "table",
                "current_source_total": 4,
            },
            "source_workspace": {
                "manifest": {
                    "sources": [
                        {
                            "content_type": "table",
                            "source_role": "metadata_table",
                            "tables": [{"name": "Sample information"}],
                        }
                    ]
                },
                "table_paths": {
                    "source_001:Sample information": "/tmp/table.jsonl"
                },
            },
            "agent_guidance": {},
            "confidence_scores": {},
            "errors": [],
        }
    )

    assert captured["allow_external_science_tools"] is False
    assert captured["allow_bio_tools"] is False
    assert result["document_info"]["document_type"] == "supplementary metadata table"


@pytest.mark.anyio
async def test_document_parser_skips_deep_react_for_long_raw_qwen(monkeypatch):
    agent = DocumentParserAgent()

    async def fallback_extract(*args, **kwargs):
        return {
            "document_type": "research_paper",
            "title": "Fallback long-doc title",
            "authors": ["Fallback Author"],
            "research_domain": "ecotoxicology",
        }

    monkeypatch.setattr(config, "llm_provider", "qwen")
    monkeypatch.setattr(agent.llm_helper, "extract_document_info", fallback_extract)
    monkeypatch.setattr(
        agent,
        "_build_dp_inner_agent",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("deep ReAct should be skipped")),
    )

    state = {
        "document_path": "examples/inputs/earthworm_4n_paper_bioRxiv.pdf",
        "document_content": "A" * 50000,
        "document_conversion": {},
        "context": {},
        "agent_guidance": {},
        "confidence_scores": {},
        "errors": [],
    }

    result = await agent.execute(state)

    assert result["document_info"]["title"] == "Fallback long-doc title"
    assert result["evidence_packets"]


def test_document_parser_reserves_react_for_source_workspace_complexity():
    simple = {
        "manifest": {
            "sources": [
                {
                    "content_type": "markdown",
                    "source_role": "main_manuscript",
                    "tables": [],
                }
            ]
        },
        "table_paths": {},
    }
    supplement = {
        "manifest": {
            "sources": [
                {
                    "content_type": "markdown",
                    "source_role": "main_manuscript",
                },
                {
                    "content_type": "markdown",
                    "source_role": "supplement",
                },
            ]
        }
    }

    assert DocumentParserAgent._needs_tool_parsing(
        simple, is_mineru_content=False, text_length=2500
    ) is False
    assert DocumentParserAgent._needs_tool_parsing(
        supplement, is_mineru_content=False, text_length=2500
    ) is True


@pytest.mark.anyio
async def test_knowledge_retriever_uses_deep_selection_and_preserves_state_shape(monkeypatch):
    agent = KnowledgeRetrieverAgent()
    monkeypatch.setattr(agent, "_load_local_package_registry", lambda: {})

    def get_available_packages(_payload):
        return {"success": True, "data": ["default", "miappe"], "error": None}

    def get_package(payload):
        package_name = payload["package_name"]
        if package_name == "default":
            return {
                "success": True,
                "data": {
                    "packageName": "default",
                    "metadata": [
                        {
                            "sheetName": "Investigation",
                            "packageName": "default",
                            "requirement": "MANDATORY",
                            "label": "investigation identifier",
                            "term": {"definition": "Investigation id", "url": "http://example.org/inv"},
                        }
                    ],
                },
                "error": None,
            }
        return {
            "success": True,
            "data": {
                "packageName": "miappe",
                "metadata": [
                    {
                        "sheetName": "Study",
                        "packageName": "miappe",
                        "requirement": "MANDATORY",
                        "label": "study title",
                        "term": {"definition": "Study title", "url": "http://example.org/study-title"},
                    },
                    {
                        "sheetName": "Study",
                        "packageName": "miappe",
                        "requirement": "OPTIONAL",
                        "label": "study description",
                        "term": {"definition": "Study description", "url": "http://example.org/study-description"},
                    },
                ],
            },
            "error": None,
        }

    agent.tools = {
        "get_available_packages": StubTool("get_available_packages", get_available_packages),
        "get_package": StubTool("get_package", get_package),
        "get_terms": StubTool("get_terms", lambda _payload: {"success": True, "data": {}, "error": None}),
        "search_terms_for_fields": StubTool("search_terms_for_fields", lambda _payload: {"success": True, "data": [], "error": None}),
        "search_fields_in_packages": StubTool("search_fields_in_packages", lambda _payload: {"success": True, "data": [], "error": None}),
    }
    agent.fair_ds_client = object()

    async def fake_invoke(*args, **kwargs):
        return KnowledgeResponse(
            selected_packages=["default", "miappe"],
            selected_optional_fields={"Study": ["study description"]},
            terms_to_search=["earthworm"],
            coverage_confidence=0.88,
        )

    async def fail_package_select(*args, **kwargs):
        raise AssertionError("fallback package selector should not be called")

    async def fail_field_select(*args, **kwargs):
        raise AssertionError("fallback field selector should not be called")

    monkeypatch.setattr(agent, "_build_kr_inner_agent", lambda *args, **kwargs: object())
    monkeypatch.setattr(agent, "_invoke_react_agent", fake_invoke)
    monkeypatch.setattr(
        "fairifier.agents.knowledge_retriever_llm_methods.llm_select_relevant_packages",
        fail_package_select,
    )
    monkeypatch.setattr(
        "fairifier.agents.knowledge_retriever_llm_methods.llm_select_fields_from_package",
        fail_field_select,
    )

    state = {
        "document_info": {
            "document_type": "research_paper",
            "research_domain": "ecotoxicology",
            "title": "Earthworm response",
            "keywords": ["earthworm"],
        },
        "context": {},
        "agent_guidance": {},
        "confidence_scores": {},
        "errors": [],
        "evidence_packets": [
            {
                "packet_id": "ep-001",
                "field_candidate": "methodology",
                "value": "RNA-seq",
                "evidence_text": "Methods section mentions RNA-seq on earthworm exposure samples.",
                "section": "Methods",
                "source_type": "mineru_markdown",
                "confidence": 0.9,
                "provenance": {"agent": "DocumentParser"},
            }
        ],
    }

    result = await agent.execute(state)

    assert len(result["retrieved_knowledge"]) == 3
    assert result["api_capabilities"]["available_packages"] == ["default", "miappe"]
    assert any(item["metadata"]["label"] == "study description" for item in result["retrieved_knowledge"])


def test_knowledge_retriever_runtime_cache_persists_across_state_snapshots():
    class CountingClient:
        def __init__(self):
            self.available_calls = 0

        def get_available_packages(self, force_refresh: bool = False):
            self.available_calls += 1
            return ["default", "soil"]

        def get_package(self, package_name: str):
            return {"packageName": package_name, "metadata": []}

        def get_terms(self, force_refresh: bool = False):
            return {}

        def search_terms_for_fields(self, term_label: str, definition: str | None = None):
            return []

        def search_fields_in_packages(self, field_label: str, package_names=None):
            return []

    agent = KnowledgeRetrieverAgent.__new__(KnowledgeRetrieverAgent)
    agent.fair_ds_client = CountingClient()
    agent.tools = {}
    agent._fairds_runtime_cache = {}
    agent._science_runtime_cache = {}

    state_one = {"retrieval_cache": {}}
    state_two = {"retrieval_cache": {}}

    tools_one = agent._build_runtime_tools(state_one)
    tools_two = agent._build_runtime_tools(state_two)
    result_one = tools_one["get_available_packages"].invoke({"force_refresh": False})
    result_two = tools_two["get_available_packages"].invoke({"force_refresh": False})

    assert result_one["success"] is True
    assert result_two["success"] is True
    assert agent.fair_ds_client.available_calls == 1
    assert state_one["retrieval_cache"]["fairds_tools"]
    assert state_two["retrieval_cache"]["fairds_tools"]


def test_knowledge_retriever_trivial_label_heuristic():
    agent = KnowledgeRetrieverAgent.__new__(KnowledgeRetrieverAgent)
    assert agent._is_trivial_metadata_label("study identifier") is True
    assert agent._is_trivial_metadata_label("sample name") is True
    assert agent._is_trivial_metadata_label("nucleotide sequence accession") is False


def test_knowledge_retriever_rebalances_non_sample_optional_fields():
    agent = KnowledgeRetrieverAgent.__new__(KnowledgeRetrieverAgent)
    final_selected_fields = [
        {"label": "study identifier", "requirement": "MANDATORY", "packageName": "default"},
        {"label": "sample name", "requirement": "MANDATORY", "packageName": "default"},
    ]
    fields_by_isa_sheet = {
        "investigation": {
            "mandatory": [{"label": "investigation identifier", "requirement": "MANDATORY"}],
            "optional": [
                {"label": "investigation objective", "requirement": "OPTIONAL"},
                {"label": "project design", "requirement": "OPTIONAL"},
                {"label": "organization", "requirement": "OPTIONAL"},
            ],
        },
        "study": {
            "mandatory": [{"label": "study identifier", "requirement": "MANDATORY"}],
            "optional": [
                {"label": "study factor", "requirement": "OPTIONAL"},
                {"label": "timepoint design", "requirement": "OPTIONAL"},
                {"label": "study title", "requirement": "OPTIONAL"},
            ],
        },
        "assay": {
            "mandatory": [],
            "optional": [
                {"label": "library strategy", "requirement": "OPTIONAL"},
                {"label": "library source", "requirement": "OPTIONAL"},
                {"label": "target gene", "requirement": "OPTIONAL"},
                {"label": "sequencing platform", "requirement": "OPTIONAL"},
            ],
        },
        "sample": {"mandatory": [{"label": "sample name", "requirement": "MANDATORY"}], "optional": []},
        "observationunit": {
            "mandatory": [],
            "optional": [
                {"label": "observation unit treatment", "requirement": "OPTIONAL"},
                {"label": "observation unit replicate", "requirement": "OPTIONAL"},
                {"label": "observation unit identifier", "requirement": "OPTIONAL"},
            ],
        },
    }

    enriched, additions = agent._rebalance_non_sample_optional_fields(
        final_selected_fields=final_selected_fields,
        fields_by_isa_sheet=fields_by_isa_sheet,
    )

    labels = {item["label"] for item in enriched}
    assert "investigation objective" in labels
    assert "project design" in labels
    assert "study factor" in labels
    assert "timepoint design" in labels
    assert "library strategy" in labels
    assert "target gene" in labels
    assert "sequencing platform" in labels
    assert additions["assay"] > 0
    assert additions["study"] > 0


def test_knowledge_retriever_candidates_use_relevance_without_domain_blacklists():
    agent = KnowledgeRetrieverAgent.__new__(KnowledgeRetrieverAgent)

    available = [
        "default",
        "soil",
        "sediment",
        "Illumina",
        "Genome",
        "human oral",
        "Plant Sample Checklist",
        "miappe",
        "pig_blood",
    ]
    doc_info = {
        "title": "Gene expression profile dynamics of earthworms exposed to ZnO nanomaterials",
        "research_domain": "Systems Biology, Nanotoxicology, Ecotoxicology",
        "keywords": ["earthworm", "soil", "RNA-seq"],
        "methodology": "RNA-seq transcriptomics",
    }
    evidence_packets = [
        {"value": "earthworm soil exposure RNA-seq"},
    ]

    excluded = agent._infer_excluded_packages(doc_info, None, available, evidence_packets)
    candidates = agent._build_candidate_package_names(
        doc_info,
        None,
        available,
        evidence_packets,
        ["default", "soil", "Illumina"],
        excluded,
    )

    assert excluded == set()
    assert "default" in candidates
    assert "soil" in candidates
    assert "Illumina" in candidates
    assert "human oral" not in candidates
    assert "Plant Sample Checklist" not in candidates


@pytest.mark.anyio
async def test_llm_package_selector_does_not_force_priority_hints():
    class StubResponse:
        content = """```json
{
  "selected_packages": ["ENA Micro B3"],
  "reasoning": "Best environmental assay package"
}
```"""

    class StubLLMHelper:
        async def _call_llm(self, messages, operation_name=None):
            return StubResponse()

    selected = await kr_llm_methods.llm_select_relevant_packages(
        StubLLMHelper(),
        doc_info={"title": "Earthworm ZnO RNA-seq"},
        all_packages=[
            {"name": "default", "field_count": 10, "mandatory_count": 8, "optional_count": 2, "sheets": ["Investigation"]},
            {"name": "soil", "field_count": 12, "mandatory_count": 6, "optional_count": 6, "sheets": ["Sample"]},
            {"name": "Illumina", "field_count": 8, "mandatory_count": 6, "optional_count": 2, "sheets": ["Assay"]},
            {"name": "ENA Micro B3", "field_count": 20, "mandatory_count": 10, "optional_count": 10, "sheets": ["Assay", "Sample"]},
        ],
        priority_package_hints=["default", "soil", "Illumina"],
    )

    assert selected == ["ENA Micro B3"]


@pytest.mark.anyio
async def test_llm_package_selector_audits_fields_without_memory_as_evidence():
    captured = {}

    class StubResponse:
        content = """```json
{
  "selected_packages": ["default", "focused-assay"],
  "reasoning": "The focused assay fields match the current source."
}
```"""

    class StubLLMHelper:
        async def _call_llm(self, messages, operation_name=None):
            captured["system"] = messages[0].content
            captured["user"] = messages[1].content
            return StubResponse()

    selected = await kr_llm_methods.llm_select_relevant_packages(
        StubLLMHelper(),
        doc_info={"title": "Current transcript assay", "methodology": "RNA sequencing"},
        all_packages=[
            {
                "name": "default",
                "description": "Core metadata.",
                "field_count": 4,
                "mandatory_count": 4,
                "optional_count": 0,
                "sheets": ["Study"],
            },
            {
                "name": "focused-assay",
                "description": "RNA sequencing assay metadata.",
                "field_count": 3,
                "mandatory_count": 1,
                "optional_count": 2,
                "sheets": ["Assay"],
                "sample_fields": ["library strategy", "library source"],
                "mandatory_fields": ["library strategy"],
                "field_contract": [
                    {
                        "label": "library strategy",
                        "level": "Assay",
                        "requirement": "MANDATORY",
                        "allowed_values": ["WGS", "RNA-Seq"],
                        "source_matched_values": ["RNA-Seq"],
                    }
                ],
            },
        ],
        prior_memory_context="Historical recommendation: select unrelated-checklist.",
        priority_package_hints=["default", "unrelated-checklist"],
        proposed_package_names=["default", "unrelated-checklist"],
        source_schema_match_hints=[
            {
                "package": "focused-assay",
                "score": 5,
                "evidence": ["library strategy=RNA-Seq"],
                "levels": ["assay"],
            }
        ],
    )

    assert selected == ["default", "focused-assay"]
    assert "Historical recommendation" not in captured["user"]
    assert "library strategy" in captured["system"]
    assert "not approvals" in captured["system"]
    assert "Re-evaluate that proposal from scratch" in captured["system"]
    assert "library strategy=RNA-Seq" in captured["system"]
    assert "Cover each represented ISA level" in captured["system"]


@pytest.mark.anyio
async def test_llm_field_selector_handles_list_based_content_blocks():
    class StubResponse:
        content = [
            {
                "type": "text",
                "text": """```json
{
  "selected_fields": ["study title", "study description"],
  "terms_to_search": ["phytosanitary regulation"]
}
```""",
            }
        ]

    class StubLLMHelper:
        async def _call_llm(self, messages, operation_name=None):
            return StubResponse()

    result = await kr_llm_methods.llm_select_fields_from_package(
        StubLLMHelper(),
        doc_info={"title": "DATASET_C proposal"},
        isa_sheet="study",
        package_name="default",
        mandatory_fields=[],
        optional_fields=[
            {"label": "study title"},
            {"label": "study description"},
            {"label": "study design type"},
        ],
    )

    assert [field["label"] for field in result["selected_fields"]] == [
        "study title",
        "study description",
    ]
    assert result["terms_to_search"] == ["phytosanitary regulation"]


def test_knowledge_retriever_extracts_packages_named_in_guidance():
    agent = KnowledgeRetrieverAgent.__new__(KnowledgeRetrieverAgent)

    guided = agent._extract_guided_package_names(
        ["air", "default", "soil", "Illumina", "ENA Micro B3", "ENA parasite sample checklist"],
        critic_feedback={
            "suggestions": [
                "Prioritize 'ENA Micro B3' for environmental microbiome context",
                "Re-query API using 'ENA parasite sample checklist'",
            ]
        },
        planner_instruction="Use soil metadata when possible, not just generic FAIR-DS package names.",
        guidance_history=["default is only for missing investigation fields"],
    )

    assert guided == ["default", "soil", "ENA Micro B3", "ENA parasite sample checklist"]
    assert "air" not in guided


def test_knowledge_retriever_normalizes_selected_packages_and_preserves_gaps():
    agent = KnowledgeRetrieverAgent.__new__(KnowledgeRetrieverAgent)

    selected, gaps = agent._normalize_selected_packages(
        ["default", "transcriptomics", "Illumina", "custom exposomics"],
        ["default", "Illumina", "soil"],
    )

    assert selected == ["default", "Illumina"]
    assert gaps == ["transcriptomics", "custom exposomics"]


def test_knowledge_retriever_builds_metadata_gap_hints_from_unmapped_requests():
    agent = KnowledgeRetrieverAgent.__new__(KnowledgeRetrieverAgent)

    hints = agent._build_metadata_gap_hints(
        doc_info={"title": "Earthworm transcriptomics under ZnO exposure", "methodology": "RNA-seq"},
        evidence_packets=[
            {
                "packet_id": "ep-001",
                "field_candidate": "transcriptomics profile",
                "value": "RNA-seq gene expression measurements",
                "evidence_text": "Methods describe transcriptomics profiling with Illumina sequencing.",
                "confidence": 0.88,
            }
        ],
        final_selected_fields=[{"label": "study title"}],
        planner_instruction="Prioritize transcriptomics metadata even if FAIR-DS lacks a dedicated package.",
        structured_gap_hints=["transcriptomics"],
        all_terms_to_search=["transcriptomics", "exposure duration"],
        term_search_outcomes={
            "transcriptomics": {"terms_found": 0, "fields_found": 0},
            "exposure duration": {"terms_found": 1, "fields_found": 0},
        },
        selected_package_names=["default", "Illumina"],
        available_package_names=["default", "Illumina", "soil"],
    )

    labels = {hint["label"] for hint in hints}

    assert "transcriptomics" in labels
    assert "transcriptomics profile" in labels
    assert "exposure duration" not in labels
    assert all(hint["status"] == "unmapped_to_fairds" for hint in hints)


def test_knowledge_retriever_does_not_regex_infer_terms_from_planner_prose():
    agent = KnowledgeRetrieverAgent.__new__(KnowledgeRetrieverAgent)

    required_terms = agent._infer_required_search_terms(
        {
            "title": "Microbiome diversity in agricultural soils",
            "methodology": "Shotgun metagenome and 16S amplicon sequencing",
        },
        (
            "Map alpha/beta/gamma diversity into FAIR-DS, distinguish shotgun metagenomes "
            "from rRNA datasets, and capture license information."
        ),
        critic_feedback={
            "suggestions": [
                "Add explicit license metadata and dataset type fields.",
                "Do not merge shotgun metagenome and 16S rRNA assays.",
            ]
        },
        evidence_packets=[
            {
                "field_candidate": "diversity metrics",
                "value": "alpha diversity, beta diversity, Shannon index",
                "evidence_text": "Results compare shotgun metagenome and 16S rRNA datasets.",
            }
        ],
    )

    assert required_terms == []


def test_kr_inner_agent_scopes_field_search_to_candidate_packages(monkeypatch):
    captured_payloads = []
    agent = KnowledgeRetrieverAgent.__new__(KnowledgeRetrieverAgent)
    agent.tools = {
        "get_available_packages": StubTool("get_available_packages", lambda _payload: {"success": True, "data": ["soil"], "error": None}),
        "get_package": StubTool("get_package", lambda payload: {"success": True, "data": {"packageName": payload["package_name"], "metadata": []}, "error": None}),
        "search_terms_for_fields": StubTool("search_terms_for_fields", lambda payload: {"success": True, "data": [], "error": None}),
        "search_fields_in_packages": StubTool(
            "search_fields_in_packages",
            lambda payload: captured_payloads.append(payload) or {"success": True, "data": [], "error": None},
        ),
    }
    agent._get_memory_files = lambda: []
    monkeypatch.setattr("fairifier.agents.knowledge_retriever.create_science_tools", lambda cache_store=None: [])
    monkeypatch.setattr(agent, "_build_react_agent", lambda **kwargs: kwargs["tools"])

    tools = agent._build_kr_inner_agent(default_candidate_packages=["soil", "ENA Micro B3"])
    search_tool = next(tool for tool in tools if tool.name == "search_package_fields")

    search_tool.invoke({"field_label": "RNA-seq", "package_names": ""})

    assert captured_payloads == [
        {"field_label": "RNA-seq", "package_names": "soil,ENA Micro B3"}
    ]


@pytest.mark.anyio
async def test_knowledge_retriever_searches_required_terms_in_selected_packages(monkeypatch):
    agent = KnowledgeRetrieverAgent()
    monkeypatch.setattr(agent, "_load_local_package_registry", lambda: {})

    def get_available_packages(_payload):
        return {
            "success": True,
            "data": ["default", "Diversity", "Rights"],
            "error": None,
        }

    def get_package(payload):
        package_name = payload["package_name"]
        if package_name == "default":
            metadata = [
                {
                    "sheetName": "Investigation",
                    "packageName": "default",
                    "requirement": "MANDATORY",
                    "label": "investigation identifier",
                    "term": {
                        "definition": "Investigation id",
                        "url": "http://example.org/inv",
                    },
                }
            ]
        else:
            metadata = []
        return {
            "success": True,
            "data": {"packageName": package_name, "metadata": metadata},
            "error": None,
        }

    captured_payloads = []

    def search_fields(payload):
        captured_payloads.append(payload.copy())
        field_label = payload["field_label"].lower()
        package_names = payload.get("package_names") or ""
        if package_names != "default,Diversity,Rights":
            return {"success": True, "data": [], "error": None}
        if field_label == "alpha diversity":
            return {
                "success": True,
                "data": [
                    {
                        "sheetName": "Study",
                        "packageName": "Diversity",
                        "requirement": "OPTIONAL",
                        "label": "alpha diversity index",
                        "term": {
                            "definition": "Alpha diversity metric",
                            "url": "http://example.org/alpha-diversity",
                        },
                    }
                ],
                "error": None,
            }
        if field_label == "data usage license":
            return {
                "success": True,
                "data": [
                    {
                        "sheetName": "Study",
                        "packageName": "Rights",
                        "requirement": "OPTIONAL",
                        "label": "data usage license",
                        "term": {
                            "definition": "License governing dataset reuse",
                            "url": "http://example.org/license",
                        },
                    }
                ],
                "error": None,
            }
        return {"success": True, "data": [], "error": None}

    agent.tools = {
        "get_available_packages": StubTool("get_available_packages", get_available_packages),
        "get_package": StubTool("get_package", get_package),
        "get_terms": StubTool("get_terms", lambda _payload: {"success": True, "data": {}, "error": None}),
        "search_terms_for_fields": StubTool("search_terms_for_fields", lambda _payload: {"success": True, "data": [], "error": None}),
        "search_fields_in_packages": StubTool("search_fields_in_packages", search_fields),
    }
    agent.fair_ds_client = object()

    async def fake_select_packages(*args, **kwargs):
        return ["default", "Diversity", "Rights"]

    async def fake_select_fields(*args, **kwargs):
        return {"selected_fields": [], "terms_to_search": []}

    monkeypatch.setattr(config, "enable_deep_agents", False)
    monkeypatch.setattr(
        "fairifier.agents.knowledge_retriever_llm_methods.llm_select_relevant_packages",
        fake_select_packages,
    )
    monkeypatch.setattr(
        "fairifier.agents.knowledge_retriever_llm_methods.llm_select_fields_from_package",
        fake_select_fields,
    )

    state = {
        "document_info": {
            "title": "Soil microbiome diversity across shotgun metagenome and 16S rRNA assays",
            "research_domain": "microbial ecology",
            "methodology": "Shotgun metagenome and 16S sequencing",
            "keywords": ["diversity", "microbiome"],
        },
        "agent_guidance": {
            "KnowledgeRetriever": (
                "Map alpha diversity and explicit license metadata, and keep shotgun metagenome "
                "separate from 16S rRNA datasets."
            )
        },
        "context": {
            "critic_feedback_by_agent": {
                "KnowledgeRetriever": {
                    "suggestions": [
                        "Search FAIR-DS globally for diversity and license fields if initial packages miss them."
                    ]
                }
            }
        },
        "plan_tasks": [
            {
                "agent_name": "KnowledgeRetriever",
                "priority_packages": ["Diversity", "Rights"],
                "search_terms": ["alpha diversity", "data usage license"],
                "focus_sheets": ["study"],
                "notes": "Machine-readable planner intent",
            }
        ],
        "confidence_scores": {},
        "errors": [],
        "evidence_packets": [
            {
                "packet_id": "ep-001",
                "field_candidate": "diversity metrics",
                "value": "alpha diversity index and licensing statement",
                "evidence_text": "The paper reports alpha diversity and reuse constraints for deposited data.",
                "confidence": 0.88,
            }
        ],
    }

    result = await agent.execute(state)
    labels = {item["metadata"]["label"] for item in result["retrieved_knowledge"]}

    assert "alpha diversity index" in labels
    assert "data usage license" in labels
    assert any(
        payload["field_label"] == "alpha diversity"
        and payload["package_names"] == "default,Diversity,Rights"
        for payload in captured_payloads
    )
    assert "alpha diversity" not in result["api_capabilities"]["uncovered_required_metadata_terms"]


@pytest.mark.anyio
@pytest.mark.skip(reason="Flaky in mixed anyio backends; covered by integration runs.")
async def test_knowledge_retriever_fetches_metadata_for_guided_selected_packages(monkeypatch):
    agent = KnowledgeRetrieverAgent.__new__(KnowledgeRetrieverAgent)
    agent.name = "KnowledgeRetriever"
    agent.logger = logging.getLogger("test.kr")
    agent.llm_helper = object()
    agent._fairds_runtime_cache = {}
    agent._science_runtime_cache = {}

    def get_available_packages(_payload):
        return {"success": True, "data": ["default", "miappe"], "error": None}

    def get_package(payload):
        package_name = payload["package_name"]
        if package_name == "default":
            metadata = [
                {
                    "sheetName": "Investigation",
                    "packageName": "default",
                    "requirement": "MANDATORY",
                    "label": "investigation identifier",
                    "term": {"definition": "Investigation id", "url": "http://example.org/inv"},
                }
            ]
        else:
            metadata = [
                {
                    "sheetName": "Study",
                    "packageName": "miappe",
                    "requirement": "MANDATORY",
                    "label": "study title",
                    "term": {"definition": "Study title", "url": "http://example.org/study-title"},
                }
            ]
        return {
            "success": True,
            "data": {"packageName": package_name, "metadata": metadata},
            "error": None,
        }

    agent.tools = {
        "get_available_packages": StubTool("get_available_packages", get_available_packages),
        "get_package": StubTool("get_package", get_package),
        "get_terms": StubTool("get_terms", lambda _payload: {"success": True, "data": {}, "error": None}),
        "search_terms_for_fields": StubTool("search_terms_for_fields", lambda _payload: {"success": True, "data": [], "error": None}),
        "search_fields_in_packages": StubTool("search_fields_in_packages", lambda _payload: {"success": True, "data": [], "error": None}),
    }
    agent.fair_ds_client = object()

    async def fake_select_packages(*args, **kwargs):
        return ["default"]

    async def fake_select_fields(*args, **kwargs):
        return {"selected_fields": [], "terms_to_search": []}

    monkeypatch.setattr(config, "enable_deep_agents", False)
    monkeypatch.setattr(agent, "_build_candidate_package_names", lambda *args, **kwargs: ["default"])
    monkeypatch.setattr(agent, "_extract_guided_package_names", lambda *args, **kwargs: ["miappe"])
    monkeypatch.setattr(
        "fairifier.agents.knowledge_retriever_llm_methods.llm_select_relevant_packages",
        fake_select_packages,
    )
    monkeypatch.setattr(
        "fairifier.agents.knowledge_retriever_llm_methods.llm_select_fields_from_package",
        fake_select_fields,
    )

    state = {
        "document_info": {"title": "Guided package fetch regression test"},
        "agent_guidance": {"KnowledgeRetriever": "Include miappe."},
        "context": {},
        "confidence_scores": {},
        "errors": [],
        "evidence_packets": [],
    }

    result = await agent.execute(state)
    labels = {item["metadata"]["label"] for item in result["retrieved_knowledge"]}

    assert "investigation identifier" in labels
    assert "study title" in labels
    assert "miappe" in result["selected_packages"]


@pytest.mark.anyio
@pytest.mark.parametrize("converged", [True, False])
async def test_knowledge_retriever_reconciles_coverage_without_losing_convergence(
    monkeypatch, converged,
):
    monkeypatch.setattr(config, "enable_deep_agents", False)
    monkeypatch.setattr(config, "fair_ds_api_url", "")
    agent = KnowledgeRetrieverAgent()
    monkeypatch.setattr(agent, "_load_local_package_registry", lambda: {})
    names = ["default", "spectral", "broad"]
    monkeypatch.setattr(agent, "_build_candidate_package_names", lambda *a, **k: names)

    def fields(package):
        levels = ["Investigation", "Study"] if package == "default" else ["Sample", "Assay"]
        return [
            {
                "sheetName": level,
                "packageName": package,
                "requirement": "MANDATORY",
                "label": f"{level.lower()} identifier",
                "term": {"definition": f"{level} identifier"},
            }
            for level in levels
        ]

    agent.fair_ds_client = object()
    agent.tools = {
        "get_package_summaries": StubTool("get_package_summaries", lambda _: {
            "success": True, "data": [
                {"name": name, "levels": [field["sheetName"].lower() for field in fields(name)]}
                for name in names
            ],
        }),
        "get_package": StubTool("get_package", lambda payload: {
            "success": True, "data": {"metadata": fields(payload["package_name"])},
        }),
        "get_terms": StubTool("get_terms", lambda _: {"success": True, "data": {}}),
        "search_terms_for_fields": StubTool("search_terms_for_fields", lambda _: {
            "success": True, "data": [],
        }),
        "search_fields_in_packages": StubTool("search_fields_in_packages", lambda _: {
            "success": True, "data": [],
        }),
    }
    # A lexical shortlist can omit a selected contract with the same ISA coverage.
    monkeypatch.setattr("fairifier.agents.knowledge_retriever.source_schema_matches", lambda *a, **k: [
        {"package": "broad", "levels": ["sample", "assay"], "score": 5.0},
    ])
    selections = iter(
        [["default", "spectral"]] * 2 if converged else
        [["default", "spectral"], ["default", "broad"],
         ["default", "spectral"], ["default", "broad"]]
    )

    async def select_packages(*args, **kwargs):
        return next(selections)

    async def select_fields(*args, **kwargs):
        return {"selected_fields": [], "terms_to_search": []}

    monkeypatch.setattr(kr_llm_methods, "llm_select_relevant_packages", select_packages)
    monkeypatch.setattr(kr_llm_methods, "llm_select_fields_from_package", select_fields)
    result = await agent.execute({
        "document_info": {"title": "Spectral measurements of material samples"},
        "context": {}, "confidence_scores": {}, "errors": [], "evidence_packets": [],
    })

    assert not result["errors"]
    trace = result["package_selection_trace"]
    assert trace["uncovered_schema_levels"] == []
    assert trace["coverage_resolved"] is True
    assert trace["stable"] is converged
    assert result["selected_packages"] == ["default", "spectral" if converged else "broad"]


def test_knowledge_retriever_skips_deep_react_for_broad_qwen_candidate_set(monkeypatch):
    agent = KnowledgeRetrieverAgent.__new__(KnowledgeRetrieverAgent)

    monkeypatch.setattr(config, "llm_provider", "qwen")
    assert agent._should_skip_deep_react(["default", "Illumina", "soil", "sediment", "water", "misc", "Genome", "built"]) is True
    assert agent._should_skip_deep_react(["default", "Illumina", "soil"]) is False


def test_json_generator_emits_inferred_extensions_for_metadata_gaps():
    agent = JSONGeneratorAgent()

    extensions = agent._build_inferred_metadata_extensions(
        [
            {
                "label": "transcriptomics",
                "source": "term_search",
                "reason": "No FAIR-DS package directly captures transcriptomics context.",
                "confidence": 0.7,
                "packet_id": "ep-001",
            }
        ],
        {"title": "Earthworm transcriptomics response"},
        [
            {
                "packet_id": "ep-001",
                "field_candidate": "transcriptomics profile",
                "value": "RNA-seq gene expression measurements",
                "evidence_text": "Methods describe transcriptomics profiling with Illumina sequencing.",
                "confidence": 0.88,
            }
        ],
    )

    assert len(extensions) == 1
    assert extensions[0]["field_name"] == "assay type"
    assert extensions[0]["value"] == "RNA-seq gene expression measurements"
    assert extensions[0]["suggested_isa_level"] == "assay"
    assert extensions[0]["suggested_requirement"] == "recommended"
    assert extensions[0]["status"] == "provisional_extension"


def test_budget_guardrails_keep_more_retry_headroom_by_default(monkeypatch):
    monkeypatch.delenv("FAIRIFIER_ALLOW_EXPENSIVE_RUNS", raising=False)
    cfg = FAIRifierConfig()
    cfg.max_step_retries = 9
    cfg.max_global_retries = 11
    cfg.react_loop_max_iterations = 15
    cfg.react_loop_max_tool_calls = 30

    apply_budget_guardrails(cfg)

    assert cfg.max_step_retries == 2
    assert cfg.max_global_retries == 5
    assert cfg.react_loop_max_iterations == 6
    assert cfg.react_loop_max_tool_calls == 18


def test_json_generator_normalizes_isa_sheet_and_extension_labels():
    agent = JSONGeneratorAgent()

    field_dict = agent._field_to_dict(
        MetadataField(
            field_name="study title",
            value="Example",
            isa_sheet="",
            package_source="default",
            required=True,
            status_reason="missing_source_reference",
        )
    )
    assert field_dict["isa_sheet"] == "study"
    assert field_dict["isa_level"] == "study"
    assert field_dict["required"] is True
    assert field_dict["requirement"] == "MANDATORY"
    assert field_dict["status_reason"] == "missing_source_reference"

    assert agent._normalize_extension_label(
        "No FAIR-DS package for functional gene metadata (nitrifier key genes)"
    ) == "functional gene metadata (nitrifier key genes)"
    assert agent._normalize_extension_label("No field for alpha/gamma diversity metrics") == "alpha/gamma diversity metrics"


def test_json_generator_injects_missing_mandatory_fields():
    agent = JSONGeneratorAgent()

    existing = [
        MetadataField(
            field_name="study title",
            value="Earthworm study",
            isa_sheet="study",
            package_source="default",
            required=True,
            metadata={"requirement": "MANDATORY", "package": "default", "isa_sheet": "Study"},
        )
    ]
    knowledge_items = [
        {
            "term": "study title",
            "definition": "Study title",
            "metadata": {
                "requirement": "MANDATORY",
                "required": True,
                "package": "default",
                "isa_sheet": "Study",
            },
        },
        {
            "term": "investigation identifier",
            "definition": "Investigation id",
            "metadata": {
                "requirement": "MANDATORY",
                "required": True,
                "package": "default",
                "isa_sheet": "Investigation",
            },
        },
    ]

    fields = agent._ensure_mandatory_fields_present(existing, knowledge_items)

    names = {f.field_name for f in fields}
    assert "study title" in names
    assert "investigation identifier" in names
    injected = next(f for f in fields if f.field_name == "investigation identifier")
    assert injected.origin == "mandatory_enforcement"
    assert injected.required is True
    injected_dict = agent._field_to_dict(injected)
    assert injected_dict["requirement"] == "MANDATORY"


def test_json_generator_extension_output_is_compact_and_deduplicated():
    agent = JSONGeneratorAgent()

    hints = [
        {
            "label": (
                "The evidence indicates GPS-linked samples across Denmark, but extracted packets do not provide actual "
                "per-sample coordinates. Latitude/longitude are mandatory in several chosen packages, so coordinate "
                "acquisition remains a key metadata gap if sample-level submission is intended."
            ),
            "source": "package_request",
            "reason": "Planner guidance",
            "confidence": 0.7,
        },
        {
            "label": (
                "The evidence indicates GPS-linked samples across Denmark, but extracted packets do not provide actual "
                "per-sample coordinates. Latitude/longitude are mandatory in several chosen packages, so coordinate "
                "acquisition remains a key metadata gap if sample-level submission is intended."
            ),
            "source": "package_request",
            "reason": "Planner guidance duplicate",
            "confidence": 0.7,
        },
    ]
    packets = [
        {
            "field_candidate": "coordinates",
            "value": "Latitude/Longitude not provided in abstract but present in supplementary tables " + "x" * 500,
            "evidence_text": "Methods mention GPS-linked sampling across Denmark " + "y" * 500,
            "confidence": 0.9,
        }
    ]

    extensions = agent._build_inferred_metadata_extensions(hints, {}, packets)

    assert len(extensions) == 1
    assert extensions[0]["field_name"] == "sample coordinate completeness"
    assert len(extensions[0]["value"]) <= 260
    assert len(extensions[0]["evidence"]) <= 220


def test_json_generator_extension_cleans_search_phrases_and_adds_schema_hints():
    agent = JSONGeneratorAgent()

    extensions = agent._build_inferred_metadata_extensions(
        [
            {
                "label": "FAIR-DS fields for de novo transcriptome assembly methods",
                "source": "package_request",
                "reason": "Planner requested an uncovered concept.",
                "confidence": 0.72,
            },
            {
                "label": "FAIR-DS fields for Gene Ontology enrichment analysis results",
                "source": "package_request",
                "reason": "Planner requested an uncovered concept.",
                "confidence": 0.72,
            },
        ],
        {
            "methodology": [
                "De novo transcriptome assembly was performed with Trinity.",
                "Gene Ontology enrichment analysis was performed with GOseq.",
            ],
        },
        [
            {
                "packet_id": "ep-methods-1",
                "field_candidate": "methodology",
                "value": "De novo transcriptome assembly was performed with Trinity.",
                "evidence_text": (
                    "Methods state that de novo transcriptome assembly was "
                    "performed with Trinity."
                ),
                "section": "Methods",
                "confidence": 0.88,
            },
            {
                "packet_id": "ep-methods-2",
                "field_candidate": "methodology",
                "value": "Gene Ontology enrichment analysis was performed with GOseq.",
                "evidence_text": "Methods report Gene Ontology enrichment analysis with GOseq.",
                "section": "Methods",
                "confidence": 0.86,
            },
        ],
    )

    assert [item["field_name"] for item in extensions] == [
        "transcriptome assembly method",
        "gene ontology enrichment analysis",
    ]
    assert all("FAIR-DS fields" not in item["field_name"] for item in extensions)
    assert extensions[0]["value"] == "De novo transcriptome assembly was performed with Trinity."
    assert "Trinity" in extensions[0]["evidence"]
    assert extensions[0]["suggested_isa_level"] == "assay"
    assert extensions[0]["suggested_requirement"] == "recommended"
    assert len({item["confidence"] for item in extensions}) > 1


def test_json_generator_extension_does_not_use_unrelated_packet_value():
    agent = JSONGeneratorAgent()

    extensions = agent._build_inferred_metadata_extensions(
        [
            {
                "label": "FAIR-DS fields for bioinformatics quality control metrics",
                "source": "package_request",
                "reason": "Planner requested an uncovered concept.",
                "confidence": 0.72,
            }
        ],
        {"research_domain": "Ecotoxicology"},
        [
            {
                "field_candidate": "keywords",
                "value": "ZnO nanomaterials",
                "evidence_text": "The abstract mentions ZnO nanomaterials and earthworm exposure.",
                "section": "Abstract",
                "confidence": 0.9,
            }
        ],
    )

    assert extensions == []


def test_json_generator_drops_unlinked_search_term_extensions():
    agent = JSONGeneratorAgent()

    extensions = agent._build_inferred_metadata_extensions(
        [
            {
                "label": "organism",
                "source": "term_search",
                "reason": "No matching term",
                "confidence": 0.68,
            },
            {
                "label": "unknown",
                "source": "evidence_packet",
                "reason": "Unmapped parser candidate",
                "packet_id": "ep-document",
            },
        ],
        {"document_type": "Document"},
        [
            {
                "packet_id": "ep-document",
                "field_candidate": "unknown",
                "value": "Document",
                "evidence_text": "Document title and abstract",
                "confidence": 0.6,
            }
        ],
    )

    assert extensions == []


def test_json_generator_builds_source_workspace_context(tmp_path):
    agent = JSONGeneratorAgent()
    summary = tmp_path / "source_workspace.md"
    summary.write_text("# Source Workspace\n\n## source_001: main.md\nrare accession", encoding="utf-8")

    context = agent._build_source_workspace_context({"summary_path": str(summary)})

    assert "Source workspace inventory" in context
    assert "source_001" in context
    assert "rare accession" in context


def test_json_generator_builds_field_specific_source_evidence(tmp_path, monkeypatch):
    from fairifier.services.source_workspace import SourceRecord, build_source_workspace

    workspace = build_source_workspace(
        [
            SourceRecord(
                source_id="source_001",
                path="main.md",
                method="direct_read",
                content="The sampling site was the Wadden Sea near Texel.",
            )
        ],
        tmp_path,
    )
    agent = JSONGeneratorAgent()
    monkeypatch.setattr("fairifier.agents.json_generator.config.source_max_search_results", 3)

    context, _ = agent._build_field_source_evidence_context(
        {
            "root_dir": str(workspace.root_dir),
            "manifest_path": str(workspace.manifest_path),
            "summary_path": str(workspace.summary_path),
            "source_paths": {key: str(path) for key, path in workspace.source_paths.items()},
            "table_paths": {},
        },
        [
            {
                "name": "sampling site",
                "description": "Location where samples were collected",
            }
        ],
    )

    assert "Field-specific source evidence" in context
    assert "sampling site" in context
    assert "source_001" in context
    assert "Wadden Sea" in context


def test_json_generator_field_source_evidence_searches_full_tables(tmp_path, monkeypatch):
    from fairifier.services.source_workspace import SourceRecord, build_source_workspace

    workspace = build_source_workspace(
        [
            SourceRecord(
                source_id="source_001",
                path="samples.csv",
                method="tabular_csv",
                content="Table file: samples.csv\nPreview rows: 1 / 2",
                content_type="table",
                tables=[
                    {
                        "name": "samples",
                        "rows": [
                            {"sample_id": "S1", "organism": "not relevant"},
                            {"sample_id": "S2", "organism": "Eisenia fetida"},
                        ],
                    }
                ],
            )
        ],
        tmp_path,
    )
    agent = JSONGeneratorAgent()
    monkeypatch.setattr("fairifier.agents.json_generator.config.metadata_max_evidence_snippets_per_field", 2)

    context, _ = agent._build_field_source_evidence_context(
        {
            "root_dir": str(workspace.root_dir),
            "manifest_path": str(workspace.manifest_path),
            "summary_path": str(workspace.summary_path),
            "source_paths": {key: str(path) for key, path in workspace.source_paths.items()},
            "table_paths": {key: str(path) for key, path in workspace.table_paths.items()},
        },
        [
            {
                "name": "organism",
                "description": "Taxonomic organism name",
            }
        ],
    )

    assert "row 1 column organism" in context
    assert "Eisenia fetida" in context


def test_json_generator_postcheck_downgrades_high_confidence_without_source_reference():
    from fairifier.models import MetadataField

    agent = JSONGeneratorAgent()
    fields = [
        MetadataField(
            field_name="sampling site",
            value="Wadden Sea",
            evidence="Methods section",
            confidence=0.92,
            status="confirmed",
        ),
        MetadataField(
            field_name="organism",
            value="Eisenia fetida",
            evidence="source_001:20-34",
            confidence=0.91,
            status="confirmed",
        ),
    ]

    reviewed, downgrades = agent._postcheck_source_grounding(fields, {"manifest_path": "/tmp/source_manifest.json"})

    assert downgrades == 1
    assert reviewed[0].confidence == 0.6
    assert reviewed[0].status == "provisional"
    assert reviewed[0].status_reason == "missing_source_reference"
    assert "missing source reference" in reviewed[0].evidence
    assert reviewed[1].confidence == 0.91
    assert reviewed[1].status == "confirmed"


def test_json_generator_warning_separates_grounding_from_low_confidence():
    agent = JSONGeneratorAgent()
    fields = [
        MetadataField(
            field_name="sampling site",
            value="Wadden Sea",
            evidence="Methods section; source grounding check: missing source reference",
            confidence=0.6,
            status="provisional",
            status_reason="missing_source_reference",
            isa_sheet="study",
        )
    ]

    output = agent._generate_json_output(fields, {}, {"document_path": "paper.md", "confidence_scores": {}})

    assert any("Source grounding issue for field 'sampling site'" in warning for warning in output["warnings"])
    assert not any("Low confidence extraction for field 'sampling site'" in warning for warning in output["warnings"])


@pytest.mark.anyio
@pytest.mark.parametrize("length_stop", [False, True])
async def test_large_mapping_batches_preserve_cells_and_reject_truncated_output(monkeypatch, length_stop):
    import json
    from types import SimpleNamespace
    from fairifier.agents.isa_value_mapper import ISAValueMapperAgent
    from fairifier.utils.isa_mapping_batches import MAX_BATCH_ENTITIES

    names = [f"attribute {i:03d}" for i in range(14)]
    row_ids = [f"assay_{i:03d}" for i in range(40)]
    plan = {"levels": [
        {"level": "investigation", "entities": [{"row_id": "investigation_a"}]},
        {"level": "study", "entities": [{"row_id": "study_a", "parent_row_id": "investigation_a"}]},
        {"level": "observationunit", "entities": [{"row_id": "unit_a", "parent_row_id": "study_a"}]},
        {"level": "sample", "entities": [{"row_id": "sample_a", "parent_row_id": "unit_a"}]},
        {"level": "assay", "entities": [
            {"row_id": row_id, "parent_row_id": "sample_a", "attributes": []}
            for row_id in row_ids
        ]},
    ]}
    fields = {"assay": [
        {"field_name": name, "value": 0 if name == names[0] else row_id + ":" + name,
         "entity_id": row_id, "value_scope": "entity", "evidence": "source_001:120"}
        for row_id in row_ids for name in names
    ]}
    calls = []
    failed = []

    async def call(messages, **kwargs):
        assert not kwargs.get("json_mode"), "Mapping must preserve the configured thinking mode"
        prompt = messages[-1].content
        if "Mapping batch scope:\n" in prompt:
            scope, _ = json.JSONDecoder().raw_decode(prompt.split("Mapping batch scope:\n", 1)[1])
            selected_rows = scope["row_ids"]
            selected_names = scope["field_names"]
        else:
            selected_rows, selected_names = row_ids, names
        calls.append((selected_rows, selected_names, prompt))
        stop = length_stop and len(calls) == 1
        if stop:
            failed.extend((row_id, name) for row_id in selected_rows for name in selected_names if name in names)
        rows = [{"assay identifier": row_id, **{
            name: 0 if name == names[0] else row_id + ":" + name
            for name in selected_names if name in names
        }} for row_id in selected_rows]
        # Even parseable output must be rejected when the provider says it
        # exhausted capacity: the remaining planned content may be missing.
        return SimpleNamespace(
            content=json.dumps({"assay": {"columns": selected_names, "rows": rows}}),
            response_metadata={"finish_reason": "length" if stop else "stop"},
        )

    agent = object.__new__(ISAValueMapperAgent)
    agent.logger = logging.getLogger("test.mapping_batches")
    monkeypatch.setattr(agent, "_get_llm", lambda state: SimpleNamespace(_call_llm=call))
    evidence = "source_001:999 Evidence for the last requested attribute."
    state = {"entity_plan": plan, "_field_evidence_by_name": {names[-1]: [evidence]}}
    result = await agent._build_matrix_with_llm(fields, [], "General context. " * 1000, None, None, None, state)

    assert len(calls) > 1
    assert all(len(rows) <= MAX_BATCH_ENTITIES and len(columns) <= 12 for rows, columns, _ in calls)
    assert all(evidence in prompt for _, columns, prompt in calls if names[-1] in columns)
    observed = {row["assay identifier"]: row for row in result["assay"]["rows"]}
    assert set(observed) == set(row_ids)
    assert set(result["assay"]["columns"]) >= set(names)
    for row_id in row_ids:
        for name in names:
            expected = "" if (row_id, name) in failed else "0" if name == names[0] else row_id + ":" + name
            assert observed[row_id][name] == expected
    if length_stop:
        assert state["needs_human_review"] is True
        assert any("truncat" in error.lower() for error in state["errors"])


def test_batched_mapping_does_not_restore_shared_values_into_unresolved_cells():
    from fairifier.agents.isa_value_mapper import ISAValueMapperAgent

    matrix = {
        "investigation": {"columns": ["description"], "rows": [{"description": ""}]},
        "assay": {"columns": ["assay identifier", "measurement"], "rows": [
            {"assay identifier": "assay_a", "measurement": ""},
            {"assay identifier": "assay_b", "measurement": ""},
        ]},
    }
    fields = {
        level: [{"field_name": name, "value": "shared proposal", "confidence": 0.99,
                 "status": "confirmed", "evidence": "source_001:12", "value_scope": "level"}]
        for level, name in (("investigation", "description"), ("assay", "measurement"))
    }
    restored = ISAValueMapperAgent._restore_high_confidence_shared_values(
        matrix, fields, allow_multi_entity_broadcast=False,
    )
    assert restored["investigation"]["rows"][0]["description"] == "shared proposal"
    assert [row["measurement"] for row in restored["assay"]["rows"]] == ["", ""]
