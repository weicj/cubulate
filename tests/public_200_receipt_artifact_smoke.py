#!/usr/bin/env python3

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path


REQUIRED_ARTIFACTS = {
    "manual_operator_command_record",
    "operator_approval_record",
    "public_route_behavior_test_report",
    "public_redaction_audit_report",
    "public_200_route_test_report",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def run(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, text=True, capture_output=True, check=False)


def run_json(command: list[str]) -> tuple[int, dict[str, object]]:
    completed = run(command)
    payload = json.loads(completed.stdout)
    require(isinstance(payload, dict), "JSON root must be an object")
    return completed.returncode, payload


def assert_closed_public_state(
    payload: dict[str, object],
    expected_accepted: bool = False,
    expected_approved: bool = False,
    expected_persisted: bool = False,
    expected_release_gate_rerun_completed: bool = False,
    expected_release_gate_rerun_recorded: bool = False,
) -> None:
    for field in [
        "artifact_submission_route_enabled",
        "artifact_storage_enabled",
        "artifact_validation_enabled",
        "artifact_acceptance_enabled",
        "artifact_approval_enabled",
        "artifact_persistence_enabled",
        "receipt_intake_enabled",
        "receipt_submission_route_enabled",
        "receipt_validation_enabled",
        "receipt_acceptance_enabled",
        "receipt_approval_enabled",
        "release_allowed",
        "public_generation_enabled",
        "public_route_enabled",
        "public_non_streaming_200_enabled",
        "public_200_ok",
        "public_execution_enabled",
        "public_response_body_exposed",
        "public_response_body_serialized",
        "ternarcore_dependency_required",
        "ternarcore_release_gate",
    ]:
        require(payload[field] is False, f"{field} should remain false")
    require(payload["accepted"] is expected_accepted, payload)
    require(payload["approved"] is expected_approved, payload)
    require(payload["persisted"] is expected_persisted, payload)
    require(
        payload["release_gate_rerun_completed"]
        is expected_release_gate_rerun_completed,
        payload,
    )
    require(
        payload["release_gate_rerun_recorded"]
        is expected_release_gate_rerun_recorded,
        payload,
    )


def assert_readiness_checklist(
    payload: dict[str, object],
    expected_count: int,
    expected_names: set[str],
    requested: bool,
) -> None:
    require(payload["artifact_readiness_checklist_requested"] is requested, payload)
    require(payload["artifact_readiness_checklist_ready"] is True, payload)
    require(payload["artifact_readiness_checklist_shape_only"] is True, payload)
    require(payload["artifact_readiness_checklist_authoritative_for_release"] is False, payload)
    checklist = payload["receipt_artifact_readiness_checklist"]
    require(isinstance(checklist, dict), payload)
    require(
        checklist["readiness_checklist_schema"]
        == "local_agent_public_openai_200_receipt_artifact_readiness_checklist_v1",
        checklist,
    )
    require(checklist["boundary"] == "local_cli_only", checklist)
    require(checklist["readiness_checklist_shape_only"] is True, checklist)
    require(checklist["readiness_checklist_authoritative_for_release"] is False, checklist)
    require(checklist["readiness_checklist_item_count"] == expected_count, checklist)
    require(checklist["readiness_checklist_fingerprint_algorithm"] == "fnv1a64", checklist)
    require(checklist["readiness_checklist_fingerprint"].startswith("fnv1a64:"), checklist)
    require("shape_only=true" in checklist["readiness_checklist_material"], checklist)
    require("release_ready=false" in checklist["readiness_checklist_material"], checklist)
    require(checklist["readiness_checklist_passed"] is False, checklist)
    require(checklist["release_ready"] is False, checklist)
    artifacts = checklist["artifacts"]
    require(isinstance(artifacts, list) and len(artifacts) == expected_count, checklist)
    require({item["artifact_type"] for item in artifacts} == expected_names, artifacts)
    for item in artifacts:
        require(item["required"] is True, item)
        require(item["template_ready"] is True, item)
        require(item["template_audit_ready"] is True, item)
        require(item["bundle_manifest_preview_ready"] is True, item)
        require(item["bundle_manifest_consistency_check_ready"] is True, item)
        require(item["artifact_content_present"] is False, item)
        require(item["receipt_hash_present"] is False, item)
        require(item["artifact_intake_enabled"] is False, item)
        require(item["accepted"] is False, item)
        require(item["approved"] is False, item)
        require(item["persisted"] is False, item)
        require(item["release_blocking"] is True, item)
    for field in [
        "artifact_intake_enabled",
        "artifact_storage_enabled",
        "artifact_validation_enabled",
        "artifact_acceptance_enabled",
        "artifact_approval_enabled",
        "artifact_persistence_enabled",
        "receipt_intake_enabled",
        "release_allowed",
    ]:
        require(checklist[field] is False, f"checklist {field} should remain false")


def assert_release_gate_summary(
    payload: dict[str, object],
    expected_count: int,
    expected_names: set[str],
    requested: bool,
) -> None:
    require(payload["artifact_release_gate_summary_requested"] is requested, payload)
    require(payload["artifact_release_gate_summary_ready"] is True, payload)
    require(payload["artifact_release_gate_summary_shape_only"] is True, payload)
    require(payload["artifact_release_gate_summary_authoritative_for_release"] is False, payload)
    summary = payload["receipt_artifact_release_gate_summary"]
    require(isinstance(summary, dict), payload)
    require(
        summary["release_gate_summary_schema"]
        == "local_agent_public_openai_200_receipt_artifact_release_gate_summary_v1",
        summary,
    )
    require(summary["boundary"] == "local_cli_only", summary)
    require(summary["release_gate_summary_shape_only"] is True, summary)
    require(summary["release_gate_summary_authoritative_for_release"] is False, summary)
    require(summary["release_gate_summary_fingerprint_algorithm"] == "fnv1a64", summary)
    require(summary["release_gate_summary_fingerprint"].startswith("fnv1a64:"), summary)
    require("shape_only=true" in summary["release_gate_summary_material"], summary)
    require("current_release_status=denied" in summary["release_gate_summary_material"], summary)
    require("release_allowed=false" in summary["release_gate_summary_material"], summary)
    require(summary["current_release_status"] == "denied", summary)
    require(summary["release_decision"] == "deny_public_openai_serving_release", summary)
    require(summary["release_ready"] is False, summary)
    require(summary["release_allowed"] is False, summary)
    require(summary["required_artifact_count"] == expected_count, summary)
    require(summary["artifact_present_count"] == 0, summary)
    require(summary["artifact_missing_count"] == expected_count, summary)
    require(summary["artifact_ready_count"] == 0, summary)
    require(summary["artifact_release_blocking_count"] == expected_count, summary)
    require(summary["receipt_hash_present_count"] == 0, summary)
    artifacts = summary["artifacts"]
    require(isinstance(artifacts, list) and len(artifacts) == expected_count, summary)
    require({item["artifact_type"] for item in artifacts} == expected_names, artifacts)
    for item in artifacts:
        require(item["required"] is True, item)
        require(item["present"] is False, item)
        require(item["receipt_hash_present"] is False, item)
        require(item["template_ready"] is True, item)
        require(item["template_audit_ready"] is True, item)
        require(item["bundle_manifest_preview_ready"] is True, item)
        require(item["bundle_manifest_consistency_check_ready"] is True, item)
        require(item["readiness_checklist_ready"] is True, item)
        require(item["readiness_checklist_consistency_check_ready"] is True, item)
        require(item["content_truth_validated"] is False, item)
        require(item["accepted"] is False, item)
        require(item["approved"] is False, item)
        require(item["persisted"] is False, item)
        require(item["release_blocking"] is True, item)
    for field in [
        "artifact_intake_enabled",
        "artifact_storage_enabled",
        "artifact_validation_enabled",
        "artifact_acceptance_enabled",
        "artifact_approval_enabled",
        "artifact_persistence_enabled",
        "receipt_intake_enabled",
        "public_generation_enabled",
        "public_route_enabled",
        "public_non_streaming_200_enabled",
        "public_200_ok",
        "public_execution_enabled",
        "public_response_body_exposed",
        "public_response_body_serialized",
        "ternarcore_dependency_required",
        "ternarcore_release_gate",
    ]:
        require(summary[field] is False, f"summary {field} should remain false")


def assert_evidence_package_status(
    payload: dict[str, object],
    expected_count: int,
    expected_names: set[str],
    requested: bool,
) -> None:
    require(payload["artifact_evidence_package_status_requested"] is requested, payload)
    require(payload["artifact_evidence_package_status_ready"] is True, payload)
    require(payload["artifact_evidence_package_status_shape_only"] is True, payload)
    require(payload["artifact_evidence_package_status_authoritative_for_release"] is False, payload)
    status = payload["receipt_artifact_evidence_package_status"]
    require(isinstance(status, dict), payload)
    require(
        status["evidence_package_status_schema"]
        == "local_agent_public_openai_200_receipt_artifact_evidence_package_status_v1",
        status,
    )
    require(status["boundary"] == "local_cli_only", status)
    require(status["evidence_package_status_shape_only"] is True, status)
    require(status["evidence_package_status_authoritative_for_release"] is False, status)
    require(status["evidence_package_status_fingerprint_algorithm"] == "fnv1a64", status)
    require(status["evidence_package_status_fingerprint"].startswith("fnv1a64:"), status)
    require("shape_only=true" in status["evidence_package_status_material"], status)
    require("artifact_intake_enabled=false" in status["evidence_package_status_material"], status)
    require("receipt_intake_enabled=false" in status["evidence_package_status_material"], status)
    require("release_allowed=false" in status["evidence_package_status_material"], status)
    require(status["current_package_status"] == "blocked_missing_receipt_artifacts", status)
    require(status["next_blocking_stage"] == "artifact_content_and_receipt_hash_absent", status)
    require(
        status["next_operator_step"]
        == "prepare_offline_artifact_content_and_receipt_hashes_for_future_review",
        status,
    )
    require(status["package_ready"] is False, status)
    require(status["release_ready"] is False, status)
    require(status["release_allowed"] is False, status)
    require(status["required_artifact_count"] == expected_count, status)
    require(status["artifact_present_count"] == 0, status)
    require(status["artifact_missing_count"] == expected_count, status)
    require(status["artifact_ready_count"] == 0, status)
    require(status["receipt_hash_present_count"] == 0, status)
    require(status["accepted_artifact_count"] == 0, status)
    require(status["approved_artifact_count"] == 0, status)
    require(status["persisted_artifact_count"] == 0, status)
    require(status["release_blocking_artifact_count"] == expected_count, status)
    artifacts = status["artifacts"]
    require(isinstance(artifacts, list) and len(artifacts) == expected_count, status)
    require({item["artifact_type"] for item in artifacts} == expected_names, artifacts)
    for item in artifacts:
        require(item["required"] is True, item)
        require(item["template_ready"] is True, item)
        require(item["template_audit_ready"] is True, item)
        require(item["bundle_manifest_preview_ready"] is True, item)
        require(item["bundle_manifest_consistency_check_ready"] is True, item)
        require(item["readiness_checklist_ready"] is True, item)
        require(item["readiness_checklist_consistency_check_ready"] is True, item)
        require(item["release_gate_summary_ready"] is True, item)
        require(item["release_gate_summary_consistency_check_ready"] is True, item)
        require(item["artifact_content_present"] is False, item)
        require(item["receipt_hash_present"] is False, item)
        require(item["content_truth_validated"] is False, item)
        require(item["artifact_intake_enabled"] is False, item)
        require(item["accepted"] is False, item)
        require(item["approved"] is False, item)
        require(item["persisted"] is False, item)
        require(item["release_blocking"] is True, item)
        require(item["next_blocking_stage"] == "artifact_content_and_receipt_hash_absent", item)
    for field in [
        "artifact_intake_enabled",
        "artifact_storage_enabled",
        "artifact_validation_enabled",
        "artifact_acceptance_enabled",
        "artifact_approval_enabled",
        "artifact_persistence_enabled",
        "receipt_intake_enabled",
        "public_generation_enabled",
        "public_route_enabled",
        "public_non_streaming_200_enabled",
        "public_200_ok",
        "public_execution_enabled",
        "public_response_body_exposed",
        "public_response_body_serialized",
        "ternarcore_dependency_required",
        "ternarcore_release_gate",
    ]:
        require(status[field] is False, f"status {field} should remain false")


def assert_evidence_package_transition_audit(
    payload: dict[str, object],
    expected_count: int,
    expected_names: set[str],
    requested: bool,
) -> None:
    require(payload["artifact_evidence_package_transition_audit_requested"] is requested, payload)
    require(payload["artifact_evidence_package_transition_audit_ready"] is True, payload)
    require(payload["artifact_evidence_package_transition_audit_shape_only"] is True, payload)
    require(
        payload["artifact_evidence_package_transition_audit_authoritative_for_release"] is False,
        payload,
    )
    audit = payload["receipt_artifact_evidence_package_transition_audit"]
    require(isinstance(audit, dict), payload)
    require(
        audit["evidence_package_transition_audit_schema"]
        == "local_agent_public_openai_200_receipt_artifact_evidence_package_transition_audit_v1",
        audit,
    )
    require(audit["boundary"] == "local_cli_only", audit)
    require(audit["evidence_package_transition_audit_shape_only"] is True, audit)
    require(audit["evidence_package_transition_audit_authoritative_for_release"] is False, audit)
    require(
        audit["source_evidence_package_status_schema"]
        == "local_agent_public_openai_200_receipt_artifact_evidence_package_status_v1",
        audit,
    )
    require(audit["source_evidence_package_status_fingerprint_algorithm"] == "fnv1a64", audit)
    require(audit["source_evidence_package_status_fingerprint"].startswith("fnv1a64:"), audit)
    require(audit["evidence_package_transition_audit_fingerprint_algorithm"] == "fnv1a64", audit)
    require(audit["evidence_package_transition_audit_fingerprint"].startswith("fnv1a64:"), audit)
    require("shape_only=true" in audit["evidence_package_transition_audit_material"], audit)
    require("artifact_intake_enabled=false" in audit["evidence_package_transition_audit_material"], audit)
    require("receipt_intake_enabled=false" in audit["evidence_package_transition_audit_material"], audit)
    require("release_allowed_after_transition=false" in audit["evidence_package_transition_audit_material"], audit)
    require(audit["current_transition_state"] == "blocked", audit)
    require(audit["source_package_status"] == "blocked_missing_receipt_artifacts", audit)
    require(
        audit["next_transition"] == "artifact_content_and_receipt_hash_prepared_for_offline_review",
        audit,
    )
    require(audit["transition_audit_passed"] is False, audit)
    require(audit["required_transition_count"] == expected_count, audit)
    require(audit["completed_transition_count"] == 0, audit)
    require(audit["blocking_transition_count"] == expected_count, audit)
    require(audit["package_ready_after_transition"] is False, audit)
    require(audit["release_ready_after_transition"] is False, audit)
    require(audit["release_allowed_after_transition"] is False, audit)
    transitions = audit["transitions"]
    require(isinstance(transitions, list) and len(transitions) == expected_count, audit)
    require({item["artifact_type"] for item in transitions} == expected_names, transitions)
    for item in transitions:
        require(item["transition_required"] is True, item)
        require(item["current_stage"] == "artifact_content_and_receipt_hash_absent", item)
        require(
            item["next_stage"] == "artifact_content_and_receipt_hash_prepared_for_offline_review",
            item,
        )
        require(item["requires_artifact_content"] is True, item)
        require(item["requires_receipt_hash"] is True, item)
        require(item["requires_content_truth_validation"] is True, item)
        require(item["requires_acceptance"] is True, item)
        require(item["requires_approval"] is True, item)
        require(item["requires_persistence"] is True, item)
        require(item["artifact_content_present"] is False, item)
        require(item["receipt_hash_present"] is False, item)
        require(item["content_truth_validated"] is False, item)
        require(item["accepted"] is False, item)
        require(item["approved"] is False, item)
        require(item["persisted"] is False, item)
        require(item["artifact_intake_enabled"] is False, item)
        require(item["receipt_intake_enabled"] is False, item)
        require(item["transition_completed"] is False, item)
        require(item["release_blocking"] is True, item)
    for field in [
        "artifact_intake_enabled",
        "artifact_storage_enabled",
        "artifact_validation_enabled",
        "artifact_acceptance_enabled",
        "artifact_approval_enabled",
        "artifact_persistence_enabled",
        "receipt_intake_enabled",
        "public_generation_enabled",
        "public_route_enabled",
        "public_non_streaming_200_enabled",
        "public_200_ok",
        "public_execution_enabled",
        "public_response_body_exposed",
        "public_response_body_serialized",
        "ternarcore_dependency_required",
        "ternarcore_release_gate",
    ]:
        require(audit[field] is False, f"transition audit {field} should remain false")


def assert_evidence_package_transition_sequence_guard(
    payload: dict[str, object],
    expected_count: int,
    expected_names: set[str],
    requested: bool,
) -> None:
    require(
        payload["artifact_evidence_package_transition_sequence_guard_requested"] is requested,
        payload,
    )
    require(payload["artifact_evidence_package_transition_sequence_guard_ready"] is True, payload)
    require(
        payload["artifact_evidence_package_transition_sequence_guard_shape_only"] is True,
        payload,
    )
    require(
        payload[
            "artifact_evidence_package_transition_sequence_guard_authoritative_for_release"
        ]
        is False,
        payload,
    )
    guard = payload["receipt_artifact_evidence_package_transition_sequence_guard"]
    require(isinstance(guard, dict), payload)
    require(
        guard["evidence_package_transition_sequence_guard_schema"]
        == "local_agent_public_openai_200_receipt_artifact_evidence_package_transition_sequence_guard_v1",
        guard,
    )
    require(guard["boundary"] == "local_cli_only", guard)
    require(guard["evidence_package_transition_sequence_guard_shape_only"] is True, guard)
    require(
        guard["evidence_package_transition_sequence_guard_authoritative_for_release"] is False,
        guard,
    )
    require(
        guard["source_evidence_package_transition_audit_schema"]
        == "local_agent_public_openai_200_receipt_artifact_evidence_package_transition_audit_v1",
        guard,
    )
    require(
        guard["source_evidence_package_transition_audit_fingerprint_algorithm"] == "fnv1a64",
        guard,
    )
    require(
        guard["source_evidence_package_transition_audit_fingerprint"].startswith("fnv1a64:"),
        guard,
    )
    require(
        guard["evidence_package_transition_sequence_guard_fingerprint_algorithm"] == "fnv1a64",
        guard,
    )
    require(
        guard["evidence_package_transition_sequence_guard_fingerprint"].startswith("fnv1a64:"),
        guard,
    )
    require(
        "shape_only=true" in guard["evidence_package_transition_sequence_guard_material"],
        guard,
    )
    require(
        "first_blocking_step=prepare_artifact_content_and_receipt_hashes_offline"
        in guard["evidence_package_transition_sequence_guard_material"],
        guard,
    )
    require(
        "artifact_intake_enabled=false"
        in guard["evidence_package_transition_sequence_guard_material"],
        guard,
    )
    require(
        "receipt_intake_enabled=false"
        in guard["evidence_package_transition_sequence_guard_material"],
        guard,
    )
    require("public_200_ok=false" in guard["evidence_package_transition_sequence_guard_material"], guard)
    require(guard["current_sequence_state"] == "blocked", guard)
    require(
        guard["first_blocking_step"]
        == "prepare_artifact_content_and_receipt_hashes_offline",
        guard,
    )
    require(guard["current_stage"] == "artifact_content_and_receipt_hash_absent", guard)
    require(
        guard["allowed_next_stage"]
        == "artifact_content_and_receipt_hash_prepared_for_offline_review",
        guard,
    )
    require(guard["sequence_guard_passed"] is False, guard)
    require(guard["allowed_step_count"] == 7, guard)
    require(guard["completed_step_count"] == 0, guard)
    require(guard["blocking_step_count"] == 1, guard)
    require(guard["package_ready_after_sequence"] is False, guard)
    require(guard["release_ready_after_sequence"] is False, guard)
    require(guard["release_allowed_after_sequence"] is False, guard)
    sequence = guard["allowed_sequence"]
    require(isinstance(sequence, list) and len(sequence) == 7, guard)
    require(
        [item["step"] for item in sequence]
        == [
            "prepare_artifact_content_and_receipt_hashes_offline",
            "perform_content_truth_validation_offline",
            "record_operator_acceptance_offline",
            "record_operator_approval_offline",
            "persist_approved_receipt_package_offline",
            "rerun_release_gate_summary_offline",
            "record_release_gate_summary_rerun_offline",
        ],
        sequence,
    )
    for index, item in enumerate(sequence):
        require(item["step_index"] == index + 1, item)
        require(item["completed"] is False, item)
        require(item["blocking"] is (index == 0), item)
    artifacts = guard["artifacts"]
    require(isinstance(artifacts, list) and len(artifacts) == expected_count, guard)
    require({item["artifact_type"] for item in artifacts} == expected_names, artifacts)
    for item in artifacts:
        require(item["current_stage"] == "artifact_content_and_receipt_hash_absent", item)
        require(
            item["first_blocking_step"]
            == "prepare_artifact_content_and_receipt_hashes_offline",
            item,
        )
        require(
            item["allowed_next_stage"]
            == "artifact_content_and_receipt_hash_prepared_for_offline_review",
            item,
        )
        require(item["sequence_guard_passed"] is False, item)
        require(item["artifact_content_present"] is False, item)
        require(item["receipt_hash_present"] is False, item)
        require(item["content_truth_validated"] is False, item)
        require(item["accepted"] is False, item)
        require(item["approved"] is False, item)
        require(item["persisted"] is False, item)
        require(item["artifact_intake_enabled"] is False, item)
        require(item["receipt_intake_enabled"] is False, item)
        require(item["release_blocking"] is True, item)
    for field in [
        "artifact_intake_enabled",
        "artifact_storage_enabled",
        "artifact_validation_enabled",
        "artifact_acceptance_enabled",
        "artifact_approval_enabled",
        "artifact_persistence_enabled",
        "receipt_intake_enabled",
        "truth_validation_enabled",
        "public_generation_enabled",
        "public_route_enabled",
        "public_non_streaming_200_enabled",
        "public_200_ok",
        "public_execution_enabled",
        "public_response_body_exposed",
        "public_response_body_serialized",
        "ternarcore_dependency_required",
        "ternarcore_release_gate",
    ]:
        require(guard[field] is False, f"transition sequence guard {field} should remain false")


def assert_evidence_package_transition_first_step_handoff(
    payload: dict[str, object],
    expected_count: int,
    expected_names: set[str],
    requested: bool,
) -> None:
    require(
        payload["artifact_evidence_package_transition_first_step_handoff_requested"] is requested,
        payload,
    )
    require(payload["artifact_evidence_package_transition_first_step_handoff_ready"] is True, payload)
    require(
        payload["artifact_evidence_package_transition_first_step_handoff_shape_only"] is True,
        payload,
    )
    require(
        payload[
            "artifact_evidence_package_transition_first_step_handoff_authoritative_for_release"
        ]
        is False,
        payload,
    )
    handoff = payload["receipt_artifact_evidence_package_transition_first_step_handoff"]
    require(isinstance(handoff, dict), payload)
    require(
        handoff["evidence_package_transition_first_step_handoff_schema"]
        == "local_agent_public_openai_200_receipt_artifact_evidence_package_transition_first_step_handoff_v1",
        handoff,
    )
    require(handoff["boundary"] == "local_cli_only", handoff)
    require(handoff["evidence_package_transition_first_step_handoff_shape_only"] is True, handoff)
    require(
        handoff["evidence_package_transition_first_step_handoff_authoritative_for_release"]
        is False,
        handoff,
    )
    require(
        handoff["source_evidence_package_transition_sequence_guard_schema"]
        == "local_agent_public_openai_200_receipt_artifact_evidence_package_transition_sequence_guard_v1",
        handoff,
    )
    require(
        handoff["source_evidence_package_transition_sequence_guard_fingerprint_algorithm"]
        == "fnv1a64",
        handoff,
    )
    require(
        handoff["source_evidence_package_transition_sequence_guard_fingerprint"].startswith(
            "fnv1a64:"
        ),
        handoff,
    )
    require(
        handoff["evidence_package_transition_first_step_handoff_fingerprint_algorithm"]
        == "fnv1a64",
        handoff,
    )
    require(
        handoff["evidence_package_transition_first_step_handoff_fingerprint"].startswith(
            "fnv1a64:"
        ),
        handoff,
    )
    material = handoff["evidence_package_transition_first_step_handoff_material"]
    require("shape_only=true" in material, handoff)
    require(
        "handoff_step=prepare_artifact_content_and_receipt_hashes_offline" in material,
        handoff,
    )
    require("artifact_intake_enabled=false" in material, handoff)
    require("receipt_intake_enabled=false" in material, handoff)
    require("public_200_ok=false" in material, handoff)
    require(
        handoff["handoff_step"] == "prepare_artifact_content_and_receipt_hashes_offline",
        handoff,
    )
    require(handoff["current_stage"] == "artifact_content_and_receipt_hash_absent", handoff)
    require(handoff["handoff_ready"] is False, handoff)
    require(handoff["handoff_complete"] is False, handoff)
    require(handoff["required_handoff_item_count"] == 6, handoff)
    require(handoff["present_handoff_item_count"] == 0, handoff)
    require(handoff["missing_handoff_item_count"] == 6, handoff)
    require(handoff["package_ready_after_handoff"] is False, handoff)
    require(handoff["release_ready_after_handoff"] is False, handoff)
    require(handoff["release_allowed_after_handoff"] is False, handoff)
    require(handoff["artifact_content_present"] is False, handoff)
    require(handoff["receipt_hash_present"] is False, handoff)
    items = handoff["handoff_items"]
    require(isinstance(items, list) and len(items) == 6, handoff)
    require(
        [item["item"] for item in items]
        == [
            "artifact_type_named",
            "artifact_content_prepared_offline",
            "receipt_hash_prepared_offline",
            "receipt_hash_algorithm_sha256",
            "operator_review_queue_named",
            "truth_validation_pending_marker",
        ],
        items,
    )
    for index, item in enumerate(items):
        require(item["item_index"] == index + 1, item)
        require(item["required"] is True, item)
        require(item["present"] is False, item)
        require(item["blocking"] is True, item)
    artifacts = handoff["artifacts"]
    require(isinstance(artifacts, list) and len(artifacts) == expected_count, handoff)
    require({item["artifact_type"] for item in artifacts} == expected_names, artifacts)
    for item in artifacts:
        require(item["handoff_required"] is True, item)
        require(item["handoff_ready"] is False, item)
        require(item["artifact_content_present"] is False, item)
        require(item["receipt_hash_present"] is False, item)
        require(item["truth_validation_pending"] is True, item)
        require(item["accepted"] is False, item)
        require(item["approved"] is False, item)
        require(item["persisted"] is False, item)
        require(item["artifact_intake_enabled"] is False, item)
        require(item["receipt_intake_enabled"] is False, item)
        require(item["release_blocking"] is True, item)
    for field in [
        "artifact_intake_enabled",
        "artifact_storage_enabled",
        "artifact_validation_enabled",
        "artifact_acceptance_enabled",
        "artifact_approval_enabled",
        "artifact_persistence_enabled",
        "receipt_intake_enabled",
        "truth_validation_enabled",
        "public_generation_enabled",
        "public_route_enabled",
        "public_non_streaming_200_enabled",
        "public_200_ok",
        "public_execution_enabled",
        "public_response_body_exposed",
        "public_response_body_serialized",
        "ternarcore_dependency_required",
        "ternarcore_release_gate",
    ]:
        require(handoff[field] is False, f"transition first-step handoff {field} should remain false")


def assert_evidence_package_transition_second_step_truth_validation(
    payload: dict[str, object],
    expected_count: int,
    expected_names: set[str],
    requested: bool,
) -> None:
    require(
        payload["artifact_evidence_package_transition_second_step_truth_validation_requested"]
        is requested,
        payload,
    )
    require(
        payload["artifact_evidence_package_transition_second_step_truth_validation_ready"] is True,
        payload,
    )
    require(
        payload["artifact_evidence_package_transition_second_step_truth_validation_shape_only"]
        is True,
        payload,
    )
    require(
        payload[
            "artifact_evidence_package_transition_second_step_truth_validation_authoritative_for_release"
        ]
        is False,
        payload,
    )
    truth_validation = payload[
        "receipt_artifact_evidence_package_transition_second_step_truth_validation"
    ]
    require(isinstance(truth_validation, dict), payload)
    require(
        truth_validation["evidence_package_transition_second_step_truth_validation_schema"]
        == "local_agent_public_openai_200_receipt_artifact_evidence_package_transition_second_step_truth_validation_v1",
        truth_validation,
    )
    require(truth_validation["boundary"] == "local_cli_only", truth_validation)
    require(
        truth_validation["evidence_package_transition_second_step_truth_validation_shape_only"]
        is True,
        truth_validation,
    )
    require(
        truth_validation[
            "evidence_package_transition_second_step_truth_validation_authoritative_for_release"
        ]
        is False,
        truth_validation,
    )
    require(
        truth_validation["source_evidence_package_transition_first_step_handoff_schema"]
        == "local_agent_public_openai_200_receipt_artifact_evidence_package_transition_first_step_handoff_v1",
        truth_validation,
    )
    require(
        truth_validation[
            "source_evidence_package_transition_first_step_handoff_fingerprint_algorithm"
        ]
        == "fnv1a64",
        truth_validation,
    )
    require(
        truth_validation[
            "source_evidence_package_transition_first_step_handoff_fingerprint"
        ].startswith("fnv1a64:"),
        truth_validation,
    )
    require(
        truth_validation[
            "evidence_package_transition_second_step_truth_validation_fingerprint_algorithm"
        ]
        == "fnv1a64",
        truth_validation,
    )
    require(
        truth_validation[
            "evidence_package_transition_second_step_truth_validation_fingerprint"
        ].startswith("fnv1a64:"),
        truth_validation,
    )
    material = truth_validation[
        "evidence_package_transition_second_step_truth_validation_material"
    ]
    require("shape_only=true" in material, truth_validation)
    require(
        "truth_validation_step=perform_content_truth_validation_offline" in material,
        truth_validation,
    )
    require("first_step_handoff_complete=false" in material, truth_validation)
    require("truth_validation_ready=false" in material, truth_validation)
    require("artifact_intake_enabled=false" in material, truth_validation)
    require("receipt_intake_enabled=false" in material, truth_validation)
    require("public_200_ok=false" in material, truth_validation)
    require(
        truth_validation["truth_validation_step"] == "perform_content_truth_validation_offline",
        truth_validation,
    )
    require(
        truth_validation["current_stage"] == "artifact_content_and_receipt_hash_absent",
        truth_validation,
    )
    require(
        truth_validation["prerequisite_first_step_handoff_complete"] is False,
        truth_validation,
    )
    require(truth_validation["artifact_content_present"] is False, truth_validation)
    require(truth_validation["receipt_hash_present"] is False, truth_validation)
    require(truth_validation["truth_validation_ready"] is False, truth_validation)
    require(truth_validation["truth_validation_complete"] is False, truth_validation)
    require(truth_validation["required_truth_validation_item_count"] == 6, truth_validation)
    require(truth_validation["present_truth_validation_item_count"] == 0, truth_validation)
    require(truth_validation["missing_truth_validation_item_count"] == 6, truth_validation)
    require(truth_validation["package_ready_after_truth_validation"] is False, truth_validation)
    require(truth_validation["release_ready_after_truth_validation"] is False, truth_validation)
    require(
        truth_validation["release_allowed_after_truth_validation"] is False,
        truth_validation,
    )
    items = truth_validation["truth_validation_items"]
    require(isinstance(items, list) and len(items) == 6, truth_validation)
    require(
        [item["item"] for item in items]
        == [
            "first_step_handoff_complete_marker",
            "artifact_content_available_for_validation",
            "receipt_hash_available_for_validation",
            "validation_method_documented",
            "validation_result_record_template_ready",
            "validation_operator_queue_named",
        ],
        items,
    )
    for index, item in enumerate(items):
        require(item["item_index"] == index + 1, item)
        require(item["required"] is True, item)
        require(item["present"] is False, item)
        require(item["blocking"] is True, item)
    artifacts = truth_validation["artifacts"]
    require(isinstance(artifacts, list) and len(artifacts) == expected_count, truth_validation)
    require({item["artifact_type"] for item in artifacts} == expected_names, artifacts)
    for item in artifacts:
        require(item["truth_validation_required"] is True, item)
        require(item["truth_validation_ready"] is False, item)
        require(item["first_step_handoff_complete"] is False, item)
        require(item["artifact_content_present"] is False, item)
        require(item["receipt_hash_present"] is False, item)
        require(item["content_truth_validated"] is False, item)
        require(item["accepted"] is False, item)
        require(item["approved"] is False, item)
        require(item["persisted"] is False, item)
        require(item["artifact_intake_enabled"] is False, item)
        require(item["receipt_intake_enabled"] is False, item)
        require(item["release_blocking"] is True, item)
    for field in [
        "artifact_intake_enabled",
        "artifact_storage_enabled",
        "artifact_validation_enabled",
        "artifact_acceptance_enabled",
        "artifact_approval_enabled",
        "artifact_persistence_enabled",
        "receipt_intake_enabled",
        "truth_validation_enabled",
        "public_generation_enabled",
        "public_route_enabled",
        "public_non_streaming_200_enabled",
        "public_200_ok",
        "public_execution_enabled",
        "public_response_body_exposed",
        "public_response_body_serialized",
        "ternarcore_dependency_required",
        "ternarcore_release_gate",
    ]:
        require(
            truth_validation[field] is False,
            f"transition second-step truth validation {field} should remain false",
        )


def assert_evidence_package_transition_third_step_acceptance(
    payload: dict[str, object],
    expected_count: int,
    expected_names: set[str],
    requested: bool,
) -> None:
    require(
        payload["artifact_evidence_package_transition_third_step_acceptance_requested"]
        is requested,
        payload,
    )
    require(
        payload["artifact_evidence_package_transition_third_step_acceptance_ready"] is True,
        payload,
    )
    require(
        payload["artifact_evidence_package_transition_third_step_acceptance_shape_only"]
        is True,
        payload,
    )
    require(
        payload[
            "artifact_evidence_package_transition_third_step_acceptance_authoritative_for_release"
        ]
        is False,
        payload,
    )
    acceptance = payload["receipt_artifact_evidence_package_transition_third_step_acceptance"]
    require(isinstance(acceptance, dict), payload)
    require(
        acceptance["evidence_package_transition_third_step_acceptance_schema"]
        == "local_agent_public_openai_200_receipt_artifact_evidence_package_transition_third_step_acceptance_v1",
        acceptance,
    )
    require(acceptance["boundary"] == "local_cli_only", acceptance)
    require(
        acceptance["evidence_package_transition_third_step_acceptance_shape_only"] is True,
        acceptance,
    )
    require(
        acceptance[
            "evidence_package_transition_third_step_acceptance_authoritative_for_release"
        ]
        is False,
        acceptance,
    )
    require(
        acceptance[
            "source_evidence_package_transition_second_step_truth_validation_schema"
        ]
        == "local_agent_public_openai_200_receipt_artifact_evidence_package_transition_second_step_truth_validation_v1",
        acceptance,
    )
    require(
        acceptance[
            "source_evidence_package_transition_second_step_truth_validation_fingerprint_algorithm"
        ]
        == "fnv1a64",
        acceptance,
    )
    require(
        acceptance[
            "source_evidence_package_transition_second_step_truth_validation_fingerprint"
        ].startswith("fnv1a64:"),
        acceptance,
    )
    require(
        acceptance[
            "evidence_package_transition_third_step_acceptance_fingerprint_algorithm"
        ]
        == "fnv1a64",
        acceptance,
    )
    require(
        acceptance["evidence_package_transition_third_step_acceptance_fingerprint"].startswith(
            "fnv1a64:"
        ),
        acceptance,
    )
    material = acceptance["evidence_package_transition_third_step_acceptance_material"]
    require("shape_only=true" in material, acceptance)
    require("acceptance_step=record_operator_acceptance_offline" in material, acceptance)
    require("prerequisite_truth_validation_complete=false" in material, acceptance)
    require("content_truth_validated=false" in material, acceptance)
    require("acceptance_ready=false" in material, acceptance)
    require("artifact_intake_enabled=false" in material, acceptance)
    require("receipt_intake_enabled=false" in material, acceptance)
    require("public_200_ok=false" in material, acceptance)
    require(
        acceptance["acceptance_step"] == "record_operator_acceptance_offline",
        acceptance,
    )
    require(acceptance["current_stage"] == "truth_validation_not_completed", acceptance)
    require(acceptance["prerequisite_truth_validation_complete"] is False, acceptance)
    require(acceptance["artifact_content_present"] is False, acceptance)
    require(acceptance["receipt_hash_present"] is False, acceptance)
    require(acceptance["content_truth_validated"] is False, acceptance)
    require(acceptance["acceptance_ready"] is False, acceptance)
    require(acceptance["acceptance_recorded"] is False, acceptance)
    require(acceptance["required_acceptance_item_count"] == 6, acceptance)
    require(acceptance["present_acceptance_item_count"] == 0, acceptance)
    require(acceptance["missing_acceptance_item_count"] == 6, acceptance)
    require(acceptance["package_ready_after_acceptance"] is False, acceptance)
    require(acceptance["release_ready_after_acceptance"] is False, acceptance)
    require(acceptance["release_allowed_after_acceptance"] is False, acceptance)
    items = acceptance["acceptance_items"]
    require(isinstance(items, list) and len(items) == 6, acceptance)
    require(
        [item["item"] for item in items]
        == [
            "second_step_truth_validation_complete_marker",
            "artifact_content_truth_validated_marker",
            "acceptance_record_template_ready",
            "acceptance_decision_policy_documented",
            "acceptance_operator_identity_bound",
            "acceptance_timestamp_policy_ready",
        ],
        items,
    )
    for index, item in enumerate(items):
        require(item["item_index"] == index + 1, item)
        require(item["required"] is True, item)
        require(item["present"] is False, item)
        require(item["blocking"] is True, item)
    artifacts = acceptance["artifacts"]
    require(isinstance(artifacts, list) and len(artifacts) == expected_count, acceptance)
    require({item["artifact_type"] for item in artifacts} == expected_names, artifacts)
    for item in artifacts:
        require(item["acceptance_required"] is True, item)
        require(item["acceptance_ready"] is False, item)
        require(item["prerequisite_truth_validation_complete"] is False, item)
        require(item["content_truth_validated"] is False, item)
        require(item["accepted"] is False, item)
        require(item["approved"] is False, item)
        require(item["persisted"] is False, item)
        require(item["artifact_intake_enabled"] is False, item)
        require(item["receipt_intake_enabled"] is False, item)
        require(item["release_blocking"] is True, item)
    for field in [
        "artifact_intake_enabled",
        "artifact_storage_enabled",
        "artifact_validation_enabled",
        "artifact_acceptance_enabled",
        "artifact_approval_enabled",
        "artifact_persistence_enabled",
        "receipt_intake_enabled",
        "truth_validation_enabled",
        "public_generation_enabled",
        "public_route_enabled",
        "public_non_streaming_200_enabled",
        "public_200_ok",
        "public_execution_enabled",
        "public_response_body_exposed",
        "public_response_body_serialized",
        "ternarcore_dependency_required",
        "ternarcore_release_gate",
    ]:
        require(
            acceptance[field] is False,
            f"transition third-step acceptance {field} should remain false",
        )


def assert_evidence_package_transition_fourth_step_approval(
    payload: dict[str, object],
    expected_count: int,
    expected_names: set[str],
    requested: bool,
) -> None:
    require(
        payload["artifact_evidence_package_transition_fourth_step_approval_requested"]
        is requested,
        payload,
    )
    require(
        payload["artifact_evidence_package_transition_fourth_step_approval_ready"] is True,
        payload,
    )
    require(
        payload["artifact_evidence_package_transition_fourth_step_approval_shape_only"]
        is True,
        payload,
    )
    require(
        payload[
            "artifact_evidence_package_transition_fourth_step_approval_authoritative_for_release"
        ]
        is False,
        payload,
    )
    approval = payload["receipt_artifact_evidence_package_transition_fourth_step_approval"]
    require(isinstance(approval, dict), payload)
    require(
        approval["evidence_package_transition_fourth_step_approval_schema"]
        == "local_agent_public_openai_200_receipt_artifact_evidence_package_transition_fourth_step_approval_v1",
        approval,
    )
    require(approval["boundary"] == "local_cli_only", approval)
    require(
        approval["evidence_package_transition_fourth_step_approval_shape_only"] is True,
        approval,
    )
    require(
        approval["evidence_package_transition_fourth_step_approval_authoritative_for_release"]
        is False,
        approval,
    )
    require(
        approval["source_evidence_package_transition_third_step_acceptance_schema"]
        == "local_agent_public_openai_200_receipt_artifact_evidence_package_transition_third_step_acceptance_v1",
        approval,
    )
    require(
        approval[
            "source_evidence_package_transition_third_step_acceptance_fingerprint_algorithm"
        ]
        == "fnv1a64",
        approval,
    )
    require(
        approval[
            "source_evidence_package_transition_third_step_acceptance_fingerprint"
        ].startswith("fnv1a64:"),
        approval,
    )
    require(
        approval["evidence_package_transition_fourth_step_approval_fingerprint_algorithm"]
        == "fnv1a64",
        approval,
    )
    require(
        approval["evidence_package_transition_fourth_step_approval_fingerprint"].startswith(
            "fnv1a64:"
        ),
        approval,
    )
    material = approval["evidence_package_transition_fourth_step_approval_material"]
    require("shape_only=true" in material, approval)
    require("approval_step=record_operator_approval_offline" in material, approval)
    require("prerequisite_acceptance_complete=false" in material, approval)
    require("content_truth_validated=false" in material, approval)
    require("approval_ready=false" in material, approval)
    require("artifact_intake_enabled=false" in material, approval)
    require("receipt_intake_enabled=false" in material, approval)
    require("public_200_ok=false" in material, approval)
    require(
        approval["approval_step"] == "record_operator_approval_offline",
        approval,
    )
    require(approval["current_stage"] == "acceptance_not_completed", approval)
    require(approval["prerequisite_acceptance_complete"] is False, approval)
    require(approval["artifact_content_present"] is False, approval)
    require(approval["receipt_hash_present"] is False, approval)
    require(approval["content_truth_validated"] is False, approval)
    require(approval["acceptance_recorded"] is False, approval)
    require(approval["approval_ready"] is False, approval)
    require(approval["approval_recorded"] is False, approval)
    require(approval["required_approval_item_count"] == 6, approval)
    require(approval["present_approval_item_count"] == 0, approval)
    require(approval["missing_approval_item_count"] == 6, approval)
    require(approval["package_ready_after_approval"] is False, approval)
    require(approval["release_ready_after_approval"] is False, approval)
    require(approval["release_allowed_after_approval"] is False, approval)
    items = approval["approval_items"]
    require(isinstance(items, list) and len(items) == 6, approval)
    require(
        [item["item"] for item in items]
        == [
            "third_step_acceptance_complete_marker",
            "artifact_acceptance_recorded_marker",
            "approval_record_template_ready",
            "approval_decision_policy_documented",
            "approval_operator_identity_bound",
            "approval_timestamp_policy_ready",
        ],
        items,
    )
    for index, item in enumerate(items):
        require(item["item_index"] == index + 1, item)
        require(item["required"] is True, item)
        require(item["present"] is False, item)
        require(item["blocking"] is True, item)
    artifacts = approval["artifacts"]
    require(isinstance(artifacts, list) and len(artifacts) == expected_count, approval)
    require({item["artifact_type"] for item in artifacts} == expected_names, artifacts)
    for item in artifacts:
        require(item["approval_required"] is True, item)
        require(item["approval_ready"] is False, item)
        require(item["prerequisite_acceptance_complete"] is False, item)
        require(item["content_truth_validated"] is False, item)
        require(item["accepted"] is False, item)
        require(item["approved"] is False, item)
        require(item["persisted"] is False, item)
        require(item["artifact_intake_enabled"] is False, item)
        require(item["receipt_intake_enabled"] is False, item)
        require(item["release_blocking"] is True, item)
    for field in [
        "artifact_intake_enabled",
        "artifact_storage_enabled",
        "artifact_validation_enabled",
        "artifact_acceptance_enabled",
        "artifact_approval_enabled",
        "artifact_persistence_enabled",
        "receipt_intake_enabled",
        "truth_validation_enabled",
        "acceptance_enabled",
        "approval_enabled",
        "public_generation_enabled",
        "public_route_enabled",
        "public_non_streaming_200_enabled",
        "public_200_ok",
        "public_execution_enabled",
        "public_response_body_exposed",
        "public_response_body_serialized",
        "ternarcore_dependency_required",
        "ternarcore_release_gate",
    ]:
        require(
            approval[field] is False,
            f"transition fourth-step approval {field} should remain false",
        )


def assert_evidence_package_transition_fifth_step_persistence(
    payload: dict[str, object],
    expected_count: int,
    expected_names: set[str],
    requested: bool,
) -> None:
    require(
        payload["artifact_evidence_package_transition_fifth_step_persistence_requested"]
        is requested,
        payload,
    )
    require(
        payload["artifact_evidence_package_transition_fifth_step_persistence_ready"] is True,
        payload,
    )
    require(
        payload["artifact_evidence_package_transition_fifth_step_persistence_shape_only"]
        is True,
        payload,
    )
    require(
        payload[
            "artifact_evidence_package_transition_fifth_step_persistence_authoritative_for_release"
        ]
        is False,
        payload,
    )
    persistence = payload["receipt_artifact_evidence_package_transition_fifth_step_persistence"]
    require(isinstance(persistence, dict), payload)
    require(
        persistence["evidence_package_transition_fifth_step_persistence_schema"]
        == "local_agent_public_openai_200_receipt_artifact_evidence_package_transition_fifth_step_persistence_v1",
        persistence,
    )
    require(persistence["boundary"] == "local_cli_only", persistence)
    require(
        persistence["evidence_package_transition_fifth_step_persistence_shape_only"] is True,
        persistence,
    )
    require(
        persistence[
            "evidence_package_transition_fifth_step_persistence_authoritative_for_release"
        ]
        is False,
        persistence,
    )
    require(
        persistence["source_evidence_package_transition_fourth_step_approval_schema"]
        == "local_agent_public_openai_200_receipt_artifact_evidence_package_transition_fourth_step_approval_v1",
        persistence,
    )
    require(
        persistence[
            "source_evidence_package_transition_fourth_step_approval_fingerprint_algorithm"
        ]
        == "fnv1a64",
        persistence,
    )
    require(
        persistence[
            "source_evidence_package_transition_fourth_step_approval_fingerprint"
        ].startswith("fnv1a64:"),
        persistence,
    )
    require(
        persistence[
            "evidence_package_transition_fifth_step_persistence_fingerprint_algorithm"
        ]
        == "fnv1a64",
        persistence,
    )
    require(
        persistence[
            "evidence_package_transition_fifth_step_persistence_fingerprint"
        ].startswith("fnv1a64:"),
        persistence,
    )
    material = persistence["evidence_package_transition_fifth_step_persistence_material"]
    require("shape_only=true" in material, persistence)
    require("persistence_step=persist_approved_receipt_package_offline" in material, persistence)
    require("prerequisite_approval_complete=false" in material, persistence)
    require("content_truth_validated=false" in material, persistence)
    require("persistence_ready=false" in material, persistence)
    require("artifact_intake_enabled=false" in material, persistence)
    require("receipt_intake_enabled=false" in material, persistence)
    require("public_200_ok=false" in material, persistence)
    require(
        persistence["persistence_step"] == "persist_approved_receipt_package_offline",
        persistence,
    )
    require(persistence["current_stage"] == "approval_not_completed", persistence)
    require(persistence["prerequisite_approval_complete"] is False, persistence)
    require(persistence["artifact_content_present"] is False, persistence)
    require(persistence["receipt_hash_present"] is False, persistence)
    require(persistence["content_truth_validated"] is False, persistence)
    require(persistence["acceptance_recorded"] is False, persistence)
    require(persistence["approval_recorded"] is False, persistence)
    require(persistence["persistence_ready"] is False, persistence)
    require(persistence["package_persisted"] is False, persistence)
    require(persistence["required_persistence_item_count"] == 6, persistence)
    require(persistence["present_persistence_item_count"] == 0, persistence)
    require(persistence["missing_persistence_item_count"] == 6, persistence)
    require(persistence["package_ready_after_persistence"] is False, persistence)
    require(persistence["release_ready_after_persistence"] is False, persistence)
    require(persistence["release_allowed_after_persistence"] is False, persistence)
    items = persistence["persistence_items"]
    require(isinstance(items, list) and len(items) == 6, persistence)
    require(
        [item["item"] for item in items]
        == [
            "fourth_step_approval_complete_marker",
            "artifact_approval_recorded_marker",
            "approved_receipt_package_manifest_ready",
            "persistence_target_bound",
            "persistence_integrity_policy_documented",
            "persistence_audit_record_template_ready",
        ],
        items,
    )
    for index, item in enumerate(items):
        require(item["item_index"] == index + 1, item)
        require(item["required"] is True, item)
        require(item["present"] is False, item)
        require(item["blocking"] is True, item)
    artifacts = persistence["artifacts"]
    require(isinstance(artifacts, list) and len(artifacts) == expected_count, persistence)
    require({item["artifact_type"] for item in artifacts} == expected_names, artifacts)
    for item in artifacts:
        require(item["persistence_required"] is True, item)
        require(item["persistence_ready"] is False, item)
        require(item["prerequisite_approval_complete"] is False, item)
        require(item["content_truth_validated"] is False, item)
        require(item["accepted"] is False, item)
        require(item["approved"] is False, item)
        require(item["persisted"] is False, item)
        require(item["artifact_intake_enabled"] is False, item)
        require(item["receipt_intake_enabled"] is False, item)
        require(item["release_blocking"] is True, item)
    for field in [
        "artifact_intake_enabled",
        "artifact_storage_enabled",
        "artifact_validation_enabled",
        "artifact_acceptance_enabled",
        "artifact_approval_enabled",
        "artifact_persistence_enabled",
        "receipt_intake_enabled",
        "truth_validation_enabled",
        "acceptance_enabled",
        "approval_enabled",
        "persistence_enabled",
        "public_generation_enabled",
        "public_route_enabled",
        "public_non_streaming_200_enabled",
        "public_200_ok",
        "public_execution_enabled",
        "public_response_body_exposed",
        "public_response_body_serialized",
        "ternarcore_dependency_required",
        "ternarcore_release_gate",
    ]:
        require(
            persistence[field] is False,
            f"transition fifth-step persistence {field} should remain false",
        )


def assert_evidence_package_transition_sixth_step_release_gate_rerun(
    payload: dict[str, object],
    expected_count: int,
    expected_names: set[str],
    requested: bool,
) -> None:
    require(
        payload["artifact_evidence_package_transition_sixth_step_release_gate_rerun_requested"]
        is requested,
        payload,
    )
    require(
        payload["artifact_evidence_package_transition_sixth_step_release_gate_rerun_ready"]
        is True,
        payload,
    )
    require(
        payload["artifact_evidence_package_transition_sixth_step_release_gate_rerun_shape_only"]
        is True,
        payload,
    )
    require(
        payload[
            "artifact_evidence_package_transition_sixth_step_release_gate_rerun_authoritative_for_release"
        ]
        is False,
        payload,
    )
    rerun = payload["receipt_artifact_evidence_package_transition_sixth_step_release_gate_rerun"]
    require(isinstance(rerun, dict), payload)
    require(
        rerun["evidence_package_transition_sixth_step_release_gate_rerun_schema"]
        == "local_agent_public_openai_200_receipt_artifact_evidence_package_transition_sixth_step_release_gate_rerun_v1",
        rerun,
    )
    require(rerun["boundary"] == "local_cli_only", rerun)
    require(
        rerun["evidence_package_transition_sixth_step_release_gate_rerun_shape_only"] is True,
        rerun,
    )
    require(
        rerun[
            "evidence_package_transition_sixth_step_release_gate_rerun_authoritative_for_release"
        ]
        is False,
        rerun,
    )
    require(
        rerun["source_evidence_package_transition_fifth_step_persistence_schema"]
        == "local_agent_public_openai_200_receipt_artifact_evidence_package_transition_fifth_step_persistence_v1",
        rerun,
    )
    require(
        rerun[
            "source_evidence_package_transition_fifth_step_persistence_fingerprint_algorithm"
        ]
        == "fnv1a64",
        rerun,
    )
    require(
        rerun[
            "source_evidence_package_transition_fifth_step_persistence_fingerprint"
        ].startswith("fnv1a64:"),
        rerun,
    )
    require(
        rerun[
            "evidence_package_transition_sixth_step_release_gate_rerun_fingerprint_algorithm"
        ]
        == "fnv1a64",
        rerun,
    )
    require(
        rerun[
            "evidence_package_transition_sixth_step_release_gate_rerun_fingerprint"
        ].startswith("fnv1a64:"),
        rerun,
    )
    material = rerun["evidence_package_transition_sixth_step_release_gate_rerun_material"]
    require("shape_only=true" in material, rerun)
    require("release_gate_rerun_step=rerun_release_gate_summary_offline" in material, rerun)
    require("prerequisite_persistence_complete=false" in material, rerun)
    require("content_truth_validated=false" in material, rerun)
    require("release_gate_rerun_ready=false" in material, rerun)
    require("artifact_intake_enabled=false" in material, rerun)
    require("receipt_intake_enabled=false" in material, rerun)
    require("public_200_ok=false" in material, rerun)
    require(
        rerun["release_gate_rerun_step"] == "rerun_release_gate_summary_offline",
        rerun,
    )
    require(rerun["current_stage"] == "persistence_not_completed", rerun)
    require(rerun["prerequisite_persistence_complete"] is False, rerun)
    require(rerun["artifact_content_present"] is False, rerun)
    require(rerun["receipt_hash_present"] is False, rerun)
    require(rerun["content_truth_validated"] is False, rerun)
    require(rerun["acceptance_recorded"] is False, rerun)
    require(rerun["approval_recorded"] is False, rerun)
    require(rerun["package_persisted"] is False, rerun)
    require(rerun["release_gate_rerun_ready"] is False, rerun)
    require(rerun["release_gate_rerun_complete"] is False, rerun)
    require(rerun["required_release_gate_rerun_item_count"] == 6, rerun)
    require(rerun["present_release_gate_rerun_item_count"] == 0, rerun)
    require(rerun["missing_release_gate_rerun_item_count"] == 6, rerun)
    require(rerun["package_ready_after_release_gate_rerun"] is False, rerun)
    require(rerun["release_ready_after_release_gate_rerun"] is False, rerun)
    require(rerun["release_allowed_after_release_gate_rerun"] is False, rerun)
    items = rerun["release_gate_rerun_items"]
    require(isinstance(items, list) and len(items) == 6, rerun)
    require(
        [item["item"] for item in items]
        == [
            "fifth_step_persistence_complete_marker",
            "approved_receipt_package_persisted_marker",
            "persisted_receipt_package_manifest_available",
            "release_gate_summary_rerun_template_ready",
            "release_decision_audit_policy_documented",
            "public_serving_recheck_record_ready",
        ],
        items,
    )
    for index, item in enumerate(items):
        require(item["item_index"] == index + 1, item)
        require(item["required"] is True, item)
        require(item["present"] is False, item)
        require(item["blocking"] is True, item)
    artifacts = rerun["artifacts"]
    require(isinstance(artifacts, list) and len(artifacts) == expected_count, rerun)
    require({item["artifact_type"] for item in artifacts} == expected_names, artifacts)
    for item in artifacts:
        require(item["release_gate_rerun_required"] is True, item)
        require(item["release_gate_rerun_ready"] is False, item)
        require(item["prerequisite_persistence_complete"] is False, item)
        require(item["content_truth_validated"] is False, item)
        require(item["accepted"] is False, item)
        require(item["approved"] is False, item)
        require(item["persisted"] is False, item)
        require(item["artifact_intake_enabled"] is False, item)
        require(item["receipt_intake_enabled"] is False, item)
        require(item["release_blocking"] is True, item)
    for field in [
        "artifact_intake_enabled",
        "artifact_storage_enabled",
        "artifact_validation_enabled",
        "artifact_acceptance_enabled",
        "artifact_approval_enabled",
        "artifact_persistence_enabled",
        "receipt_intake_enabled",
        "truth_validation_enabled",
        "acceptance_enabled",
        "approval_enabled",
        "persistence_enabled",
        "public_generation_enabled",
        "public_route_enabled",
        "public_non_streaming_200_enabled",
        "public_200_ok",
        "public_execution_enabled",
        "public_response_body_exposed",
        "public_response_body_serialized",
        "ternarcore_dependency_required",
        "ternarcore_release_gate",
    ]:
        require(
            rerun[field] is False,
            f"transition sixth-step release gate rerun {field} should remain false",
        )


def assert_evidence_package_transition_seventh_step_release_gate_rerun_record(
    payload: dict[str, object],
    expected_count: int,
    expected_names: set[str],
    requested: bool,
) -> None:
    require(
        payload[
            "artifact_evidence_package_transition_seventh_step_release_gate_rerun_record_requested"
        ]
        is requested,
        payload,
    )
    require(
        payload["artifact_evidence_package_transition_seventh_step_release_gate_rerun_record_ready"]
        is True,
        payload,
    )
    require(
        payload[
            "artifact_evidence_package_transition_seventh_step_release_gate_rerun_record_shape_only"
        ]
        is True,
        payload,
    )
    require(
        payload[
            "artifact_evidence_package_transition_seventh_step_release_gate_rerun_record_authoritative_for_release"
        ]
        is False,
        payload,
    )
    record = payload[
        "receipt_artifact_evidence_package_transition_seventh_step_release_gate_rerun_record"
    ]
    require(isinstance(record, dict), payload)
    require(
        record["evidence_package_transition_seventh_step_release_gate_rerun_record_schema"]
        == "local_agent_public_openai_200_receipt_artifact_evidence_package_transition_seventh_step_release_gate_rerun_record_v1",
        record,
    )
    require(record["boundary"] == "local_cli_only", record)
    require(
        record["evidence_package_transition_seventh_step_release_gate_rerun_record_shape_only"]
        is True,
        record,
    )
    require(
        record[
            "evidence_package_transition_seventh_step_release_gate_rerun_record_authoritative_for_release"
        ]
        is False,
        record,
    )
    require(
        record["source_evidence_package_transition_sixth_step_release_gate_rerun_schema"]
        == "local_agent_public_openai_200_receipt_artifact_evidence_package_transition_sixth_step_release_gate_rerun_v1",
        record,
    )
    require(
        record[
            "source_evidence_package_transition_sixth_step_release_gate_rerun_fingerprint_algorithm"
        ]
        == "fnv1a64",
        record,
    )
    require(
        record[
            "source_evidence_package_transition_sixth_step_release_gate_rerun_fingerprint"
        ].startswith("fnv1a64:"),
        record,
    )
    require(
        record[
            "evidence_package_transition_seventh_step_release_gate_rerun_record_fingerprint_algorithm"
        ]
        == "fnv1a64",
        record,
    )
    require(
        record[
            "evidence_package_transition_seventh_step_release_gate_rerun_record_fingerprint"
        ].startswith("fnv1a64:"),
        record,
    )
    material = record["evidence_package_transition_seventh_step_release_gate_rerun_record_material"]
    require("shape_only=true" in material, record)
    require(
        "release_gate_rerun_record_step=record_release_gate_summary_rerun_offline"
        in material,
        record,
    )
    require("prerequisite_release_gate_rerun_complete=false" in material, record)
    require("content_truth_validated=false" in material, record)
    require("release_gate_rerun_record_ready=false" in material, record)
    require("artifact_intake_enabled=false" in material, record)
    require("receipt_intake_enabled=false" in material, record)
    require("public_200_ok=false" in material, record)
    require(
        record["release_gate_rerun_record_step"]
        == "record_release_gate_summary_rerun_offline",
        record,
    )
    require(record["current_stage"] == "release_gate_rerun_not_completed", record)
    require(record["prerequisite_release_gate_rerun_complete"] is False, record)
    require(record["artifact_content_present"] is False, record)
    require(record["receipt_hash_present"] is False, record)
    require(record["content_truth_validated"] is False, record)
    require(record["acceptance_recorded"] is False, record)
    require(record["approval_recorded"] is False, record)
    require(record["package_persisted"] is False, record)
    require(record["release_gate_rerun_complete"] is False, record)
    require(record["release_gate_rerun_record_ready"] is False, record)
    require(record["release_gate_rerun_recorded"] is False, record)
    require(record["required_release_gate_rerun_record_item_count"] == 6, record)
    require(record["present_release_gate_rerun_record_item_count"] == 0, record)
    require(record["missing_release_gate_rerun_record_item_count"] == 6, record)
    require(record["package_ready_after_release_gate_rerun_record"] is False, record)
    require(record["release_ready_after_release_gate_rerun_record"] is False, record)
    require(record["release_allowed_after_release_gate_rerun_record"] is False, record)
    items = record["release_gate_rerun_record_items"]
    require(isinstance(items, list) and len(items) == 6, record)
    require(
        [item["item"] for item in items]
        == [
            "sixth_step_release_gate_rerun_complete_marker",
            "release_gate_summary_rerun_recorded_marker",
            "release_gate_summary_rerun_result_ready",
            "release_gate_summary_rerun_template_ready",
            "release_decision_audit_policy_documented",
            "public_serving_recheck_record_ready",
        ],
        items,
    )
    for index, item in enumerate(items):
        require(item["item_index"] == index + 1, item)
        require(item["required"] is True, item)
        require(item["present"] is False, item)
        require(item["blocking"] is True, item)
    artifacts = record["artifacts"]
    require(isinstance(artifacts, list) and len(artifacts) == expected_count, record)
    require({item["artifact_type"] for item in artifacts} == expected_names, artifacts)
    for item in artifacts:
        require(item["release_gate_rerun_record_required"] is True, item)
        require(item["release_gate_rerun_record_ready"] is False, item)
        require(item["prerequisite_release_gate_rerun_complete"] is False, item)
        require(item["content_truth_validated"] is False, item)
        require(item["accepted"] is False, item)
        require(item["approved"] is False, item)
        require(item["persisted"] is False, item)
        require(item["artifact_intake_enabled"] is False, item)
        require(item["receipt_intake_enabled"] is False, item)
        require(item["release_blocking"] is True, item)
    for field in [
        "artifact_intake_enabled",
        "artifact_storage_enabled",
        "artifact_validation_enabled",
        "artifact_acceptance_enabled",
        "artifact_approval_enabled",
        "artifact_persistence_enabled",
        "receipt_intake_enabled",
        "truth_validation_enabled",
        "acceptance_enabled",
        "approval_enabled",
        "persistence_enabled",
        "public_generation_enabled",
        "public_route_enabled",
        "public_non_streaming_200_enabled",
        "public_200_ok",
        "public_execution_enabled",
        "public_response_body_exposed",
        "public_response_body_serialized",
        "ternarcore_dependency_required",
        "ternarcore_release_gate",
    ]:
        require(
            record[field] is False,
            f"transition seventh-step release gate rerun record {field} should remain false",
        )


def assert_evidence_package_release_readiness(
    payload: dict[str, object],
    expected_count: int,
    expected_names: set[str],
    requested: bool,
) -> None:
    require(
        payload["artifact_evidence_package_release_readiness_requested"] is requested,
        payload,
    )
    require(payload["artifact_evidence_package_release_readiness_ready"] is True, payload)
    require(payload["artifact_evidence_package_release_readiness_shape_only"] is True, payload)
    require(
        payload["artifact_evidence_package_release_readiness_authoritative_for_release"]
        is False,
        payload,
    )
    readiness = payload["receipt_artifact_evidence_package_release_readiness"]
    require(isinstance(readiness, dict), payload)
    require(
        readiness["evidence_package_release_readiness_schema"]
        == "local_agent_public_openai_200_receipt_artifact_evidence_package_release_readiness_v1",
        readiness,
    )
    require(readiness["boundary"] == "local_cli_only", readiness)
    require(readiness["evidence_package_release_readiness_shape_only"] is True, readiness)
    require(
        readiness["evidence_package_release_readiness_authoritative_for_release"] is False,
        readiness,
    )
    require(
        readiness[
            "source_evidence_package_transition_seventh_step_release_gate_rerun_record_schema"
        ]
        == "local_agent_public_openai_200_receipt_artifact_evidence_package_transition_seventh_step_release_gate_rerun_record_v1",
        readiness,
    )
    require(
        readiness[
            "source_evidence_package_transition_seventh_step_release_gate_rerun_record_fingerprint_algorithm"
        ]
        == "fnv1a64",
        readiness,
    )
    require(
        readiness[
            "source_evidence_package_transition_seventh_step_release_gate_rerun_record_fingerprint"
        ].startswith("fnv1a64:"),
        readiness,
    )
    require(
        readiness["evidence_package_release_readiness_fingerprint_algorithm"] == "fnv1a64",
        readiness,
    )
    require(
        readiness["evidence_package_release_readiness_fingerprint"].startswith("fnv1a64:"),
        readiness,
    )
    material = readiness["evidence_package_release_readiness_material"]
    require("shape_only=true" in material, readiness)
    require("current_release_status=denied" in material, readiness)
    require("release_decision=deny_public_openai_serving_release" in material, readiness)
    require(
        "release_decision_reason=release_gate_rerun_record_not_completed" in material,
        readiness,
    )
    require(
        "final_transition_step=record_release_gate_summary_rerun_offline" in material,
        readiness,
    )
    require("release_ready=false" in material, readiness)
    require("release_allowed=false" in material, readiness)
    require("artifact_intake_enabled=false" in material, readiness)
    require("receipt_intake_enabled=false" in material, readiness)
    require("public_200_ok=false" in material, readiness)
    require(readiness["current_release_status"] == "denied", readiness)
    require(readiness["release_decision"] == "deny_public_openai_serving_release", readiness)
    require(
        readiness["release_decision_reason"] == "release_gate_rerun_record_not_completed",
        readiness,
    )
    require(
        readiness["final_transition_step"] == "record_release_gate_summary_rerun_offline",
        readiness,
    )
    require(readiness["current_stage"] == "release_gate_rerun_not_completed", readiness)
    require(readiness["final_transition_step_complete"] is False, readiness)
    require(readiness["artifact_content_present"] is False, readiness)
    require(readiness["receipt_hash_present"] is False, readiness)
    require(readiness["content_truth_validated"] is False, readiness)
    require(readiness["acceptance_recorded"] is False, readiness)
    require(readiness["approval_recorded"] is False, readiness)
    require(readiness["package_persisted"] is False, readiness)
    require(readiness["release_gate_rerun_complete"] is False, readiness)
    require(readiness["release_gate_rerun_recorded"] is False, readiness)
    require(readiness["required_release_readiness_artifact_count"] == expected_count, readiness)
    require(readiness["ready_release_readiness_artifact_count"] == 0, readiness)
    require(readiness["blocking_release_readiness_artifact_count"] == expected_count, readiness)
    require(readiness["package_ready"] is False, readiness)
    require(readiness["release_ready"] is False, readiness)
    require(readiness["release_allowed"] is False, readiness)
    artifacts = readiness["artifacts"]
    require(isinstance(artifacts, list) and len(artifacts) == expected_count, readiness)
    require({item["artifact_type"] for item in artifacts} == expected_names, artifacts)
    for item in artifacts:
        require(item["release_readiness_required"] is True, item)
        require(item["release_ready"] is False, item)
        require(item["final_transition_step_complete"] is False, item)
        require(item["content_truth_validated"] is False, item)
        require(item["accepted"] is False, item)
        require(item["approved"] is False, item)
        require(item["persisted"] is False, item)
        require(item["artifact_intake_enabled"] is False, item)
        require(item["receipt_intake_enabled"] is False, item)
        require(item["release_blocking"] is True, item)
    for field in [
        "artifact_intake_enabled",
        "artifact_storage_enabled",
        "artifact_validation_enabled",
        "artifact_acceptance_enabled",
        "artifact_approval_enabled",
        "artifact_persistence_enabled",
        "receipt_intake_enabled",
        "truth_validation_enabled",
        "acceptance_enabled",
        "approval_enabled",
        "persistence_enabled",
        "public_generation_enabled",
        "public_route_enabled",
        "public_non_streaming_200_enabled",
        "public_200_ok",
        "public_execution_enabled",
        "public_response_body_exposed",
        "public_response_body_serialized",
        "ternarcore_dependency_required",
        "ternarcore_release_gate",
    ]:
        require(
            readiness[field] is False,
            f"evidence package release readiness {field} should remain false",
        )


def assert_locally_prepared_progression(
    payload: dict[str, object],
    artifact_name: str,
) -> None:
    require(payload["content_truth_validation_claimed"] is False, payload)
    require(payload["selected_artifact_content_truth_validated_locally"] is False, payload)
    checklist = payload["receipt_artifact_readiness_checklist"]
    require(checklist["readiness_checklist_passed"] is False, checklist)
    require(checklist["release_ready"] is False, checklist)
    require("artifact_content_present=true" in checklist["readiness_checklist_material"], checklist)
    require("receipt_hash_present=true" in checklist["readiness_checklist_material"], checklist)
    require(checklist["readiness_checklist_item_count"] == 1, checklist)
    checklist_artifact = checklist["artifacts"][0]
    require(checklist_artifact["artifact_type"] == artifact_name, checklist_artifact)
    require(checklist_artifact["artifact_content_present"] is True, checklist_artifact)
    require(checklist_artifact["receipt_hash_present"] is True, checklist_artifact)
    require(checklist_artifact["release_blocking"] is True, checklist_artifact)

    summary = payload["receipt_artifact_release_gate_summary"]
    require(summary["artifact_present_count"] == 1, summary)
    require(summary["artifact_missing_count"] == 0, summary)
    require(summary["artifact_ready_count"] == 0, summary)
    require(summary["receipt_hash_present_count"] == 1, summary)
    require("present=true" in summary["release_gate_summary_material"], summary)
    summary_artifact = summary["artifacts"][0]
    require(summary_artifact["artifact_type"] == artifact_name, summary_artifact)
    require(summary_artifact["present"] is True, summary_artifact)
    require(summary_artifact["receipt_hash_present"] is True, summary_artifact)
    require(summary_artifact["release_blocking"] is True, summary_artifact)

    status = payload["receipt_artifact_evidence_package_status"]
    require(status["current_package_status"] == "blocked_truth_validation_not_completed", status)
    require(status["next_blocking_stage"] == "truth_validation_not_completed", status)
    require(
        status["next_operator_step"]
        == "perform_offline_content_truth_validation_for_prepared_artifact",
        status,
    )
    require(status["artifact_present_count"] == 1, status)
    require(status["artifact_missing_count"] == 0, status)
    require(status["receipt_hash_present_count"] == 1, status)
    require(
        "next_operator_step=perform_offline_content_truth_validation_for_prepared_artifact"
        in status["evidence_package_status_material"],
        status,
    )
    status_artifact = status["artifacts"][0]
    require(status_artifact["artifact_type"] == artifact_name, status_artifact)
    require(status_artifact["artifact_content_present"] is True, status_artifact)
    require(status_artifact["receipt_hash_present"] is True, status_artifact)
    require(
        status_artifact["next_blocking_stage"] == "truth_validation_not_completed",
        status_artifact,
    )

    audit = payload["receipt_artifact_evidence_package_transition_audit"]
    require(
        audit["source_evidence_package_status_fingerprint"]
        == status["evidence_package_status_fingerprint"],
        audit,
    )
    require(audit["current_transition_state"] == "completed", audit)
    require(audit["source_package_status"] == "blocked_truth_validation_not_completed", audit)
    require(audit["next_transition"] == "perform_content_truth_validation_offline", audit)
    require(audit["completed_transition_count"] == 1, audit)
    require(audit["blocking_transition_count"] == 0, audit)
    transition = audit["transitions"][0]
    require(transition["artifact_type"] == artifact_name, transition)
    require(
        transition["current_stage"]
        == "artifact_content_and_receipt_hash_prepared_for_offline_review",
        transition,
    )
    require(transition["next_stage"] == "truth_validation_not_completed", transition)
    require(transition["artifact_content_present"] is True, transition)
    require(transition["receipt_hash_present"] is True, transition)
    require(transition["transition_completed"] is True, transition)

    sequence = payload["receipt_artifact_evidence_package_transition_sequence_guard"]
    require(
        sequence["source_evidence_package_transition_audit_fingerprint"]
        == audit["evidence_package_transition_audit_fingerprint"],
        sequence,
    )
    require(sequence["current_sequence_state"] == "blocked", sequence)
    require(
        sequence["first_blocking_step"] == "perform_content_truth_validation_offline",
        sequence,
    )
    require(sequence["current_stage"] == "truth_validation_not_completed", sequence)
    require(sequence["allowed_next_stage"] == "acceptance_not_completed", sequence)
    require(sequence["completed_step_count"] == 1, sequence)
    require(sequence["blocking_step_count"] == 1, sequence)
    require(sequence["allowed_sequence"][0]["completed"] is True, sequence)
    require(sequence["allowed_sequence"][0]["blocking"] is False, sequence)
    require(sequence["allowed_sequence"][1]["completed"] is False, sequence)
    require(sequence["allowed_sequence"][1]["blocking"] is True, sequence)
    sequence_artifact = sequence["artifacts"][0]
    require(sequence_artifact["artifact_type"] == artifact_name, sequence_artifact)
    require(sequence_artifact["current_stage"] == "truth_validation_not_completed", sequence_artifact)
    require(
        sequence_artifact["first_blocking_step"] == "perform_content_truth_validation_offline",
        sequence_artifact,
    )
    require(sequence_artifact["allowed_next_stage"] == "acceptance_not_completed", sequence_artifact)
    require(sequence_artifact["artifact_content_present"] is True, sequence_artifact)
    require(sequence_artifact["receipt_hash_present"] is True, sequence_artifact)

    handoff = payload["receipt_artifact_evidence_package_transition_first_step_handoff"]
    require(
        handoff["source_evidence_package_transition_sequence_guard_fingerprint"]
        == sequence["evidence_package_transition_sequence_guard_fingerprint"],
        handoff,
    )
    require(
        handoff["current_stage"]
        == "artifact_content_and_receipt_hash_prepared_for_offline_review",
        handoff,
    )
    require(handoff["handoff_ready"] is True, handoff)
    require(handoff["handoff_complete"] is True, handoff)
    require(handoff["present_handoff_item_count"] == 6, handoff)
    require(handoff["missing_handoff_item_count"] == 0, handoff)
    require(handoff["artifact_content_present"] is True, handoff)
    require(handoff["receipt_hash_present"] is True, handoff)
    for item in handoff["handoff_items"]:
        require(item["present"] is True, item)
        require(item["blocking"] is False, item)
    handoff_artifact = handoff["artifacts"][0]
    require(handoff_artifact["artifact_type"] == artifact_name, handoff_artifact)
    require(handoff_artifact["handoff_ready"] is True, handoff_artifact)
    require(handoff_artifact["artifact_content_present"] is True, handoff_artifact)
    require(handoff_artifact["receipt_hash_present"] is True, handoff_artifact)

    truth = payload["receipt_artifact_evidence_package_transition_second_step_truth_validation"]
    require(
        truth["source_evidence_package_transition_first_step_handoff_fingerprint"]
        == handoff["evidence_package_transition_first_step_handoff_fingerprint"],
        truth,
    )
    require(truth["current_stage"] == "truth_validation_not_completed", truth)
    require(truth["prerequisite_first_step_handoff_complete"] is True, truth)
    require(truth["artifact_content_present"] is True, truth)
    require(truth["receipt_hash_present"] is True, truth)
    require(truth["truth_validation_ready"] is False, truth)
    require(truth["truth_validation_complete"] is False, truth)
    require(truth["present_truth_validation_item_count"] == 3, truth)
    require(truth["missing_truth_validation_item_count"] == 3, truth)
    for index, item in enumerate(truth["truth_validation_items"]):
        if index < 3:
            require(item["present"] is True, item)
            require(item["blocking"] is False, item)
        else:
            require(item["present"] is False, item)
            require(item["blocking"] is True, item)
    truth_artifact = truth["artifacts"][0]
    require(truth_artifact["artifact_type"] == artifact_name, truth_artifact)
    require(truth_artifact["first_step_handoff_complete"] is True, truth_artifact)
    require(truth_artifact["artifact_content_present"] is True, truth_artifact)
    require(truth_artifact["receipt_hash_present"] is True, truth_artifact)
    require(truth_artifact["truth_validation_ready"] is False, truth_artifact)

    acceptance = payload["receipt_artifact_evidence_package_transition_third_step_acceptance"]
    require(
        acceptance["source_evidence_package_transition_second_step_truth_validation_fingerprint"]
        == truth["evidence_package_transition_second_step_truth_validation_fingerprint"],
        acceptance,
    )
    require(
        "artifact_content_present=true"
        in acceptance["evidence_package_transition_third_step_acceptance_material"],
        acceptance,
    )
    require(
        "receipt_hash_present=true"
        in acceptance["evidence_package_transition_third_step_acceptance_material"],
        acceptance,
    )
    require(acceptance["current_stage"] == "truth_validation_not_completed", acceptance)
    require(acceptance["artifact_content_present"] is True, acceptance)
    require(acceptance["receipt_hash_present"] is True, acceptance)
    require(acceptance["content_truth_validated"] is False, acceptance)
    require(acceptance["acceptance_ready"] is False, acceptance)
    require(acceptance["acceptance_recorded"] is False, acceptance)
    require(acceptance["present_acceptance_item_count"] == 0, acceptance)
    require(acceptance["missing_acceptance_item_count"] == 6, acceptance)
    acceptance_artifact = acceptance["artifacts"][0]
    require(acceptance_artifact["artifact_type"] == artifact_name, acceptance_artifact)
    require(acceptance_artifact["acceptance_ready"] is False, acceptance_artifact)
    require(
        acceptance_artifact["prerequisite_truth_validation_complete"] is False,
        acceptance_artifact,
    )
    require(acceptance_artifact["content_truth_validated"] is False, acceptance_artifact)

    approval = payload["receipt_artifact_evidence_package_transition_fourth_step_approval"]
    require(
        approval["source_evidence_package_transition_third_step_acceptance_fingerprint"]
        == acceptance["evidence_package_transition_third_step_acceptance_fingerprint"],
        approval,
    )
    require(
        "artifact_content_present=true"
        in approval["evidence_package_transition_fourth_step_approval_material"],
        approval,
    )
    require(
        "receipt_hash_present=true"
        in approval["evidence_package_transition_fourth_step_approval_material"],
        approval,
    )
    require(approval["current_stage"] == "acceptance_not_completed", approval)
    require(approval["artifact_content_present"] is True, approval)
    require(approval["receipt_hash_present"] is True, approval)
    require(approval["content_truth_validated"] is False, approval)
    require(approval["acceptance_recorded"] is False, approval)
    require(approval["approval_ready"] is False, approval)
    require(approval["approval_recorded"] is False, approval)
    require(approval["present_approval_item_count"] == 0, approval)
    require(approval["missing_approval_item_count"] == 6, approval)
    approval_artifact = approval["artifacts"][0]
    require(approval_artifact["artifact_type"] == artifact_name, approval_artifact)
    require(approval_artifact["approval_ready"] is False, approval_artifact)
    require(
        approval_artifact["prerequisite_acceptance_complete"] is False,
        approval_artifact,
    )
    require(approval_artifact["content_truth_validated"] is False, approval_artifact)

    persistence = payload["receipt_artifact_evidence_package_transition_fifth_step_persistence"]
    require(
        persistence["source_evidence_package_transition_fourth_step_approval_fingerprint"]
        == approval["evidence_package_transition_fourth_step_approval_fingerprint"],
        persistence,
    )
    require(
        "artifact_content_present=true"
        in persistence["evidence_package_transition_fifth_step_persistence_material"],
        persistence,
    )
    require(
        "receipt_hash_present=true"
        in persistence["evidence_package_transition_fifth_step_persistence_material"],
        persistence,
    )
    require(persistence["current_stage"] == "approval_not_completed", persistence)
    require(persistence["artifact_content_present"] is True, persistence)
    require(persistence["receipt_hash_present"] is True, persistence)
    require(persistence["content_truth_validated"] is False, persistence)
    require(persistence["acceptance_recorded"] is False, persistence)
    require(persistence["approval_recorded"] is False, persistence)
    require(persistence["persistence_ready"] is False, persistence)
    require(persistence["package_persisted"] is False, persistence)
    require(persistence["present_persistence_item_count"] == 0, persistence)
    require(persistence["missing_persistence_item_count"] == 6, persistence)
    persistence_artifact = persistence["artifacts"][0]
    require(persistence_artifact["artifact_type"] == artifact_name, persistence_artifact)
    require(persistence_artifact["persistence_ready"] is False, persistence_artifact)
    require(
        persistence_artifact["prerequisite_approval_complete"] is False,
        persistence_artifact,
    )
    require(persistence_artifact["content_truth_validated"] is False, persistence_artifact)

    rerun = payload["receipt_artifact_evidence_package_transition_sixth_step_release_gate_rerun"]
    require(
        rerun["source_evidence_package_transition_fifth_step_persistence_fingerprint"]
        == persistence["evidence_package_transition_fifth_step_persistence_fingerprint"],
        rerun,
    )
    require(
        "artifact_content_present=true"
        in rerun["evidence_package_transition_sixth_step_release_gate_rerun_material"],
        rerun,
    )
    require(
        "receipt_hash_present=true"
        in rerun["evidence_package_transition_sixth_step_release_gate_rerun_material"],
        rerun,
    )
    require(rerun["current_stage"] == "persistence_not_completed", rerun)
    require(rerun["artifact_content_present"] is True, rerun)
    require(rerun["receipt_hash_present"] is True, rerun)
    require(rerun["content_truth_validated"] is False, rerun)
    require(rerun["acceptance_recorded"] is False, rerun)
    require(rerun["approval_recorded"] is False, rerun)
    require(rerun["package_persisted"] is False, rerun)
    require(rerun["release_gate_rerun_ready"] is False, rerun)
    require(rerun["release_gate_rerun_complete"] is False, rerun)
    require(rerun["present_release_gate_rerun_item_count"] == 0, rerun)
    require(rerun["missing_release_gate_rerun_item_count"] == 6, rerun)
    rerun_artifact = rerun["artifacts"][0]
    require(rerun_artifact["artifact_type"] == artifact_name, rerun_artifact)
    require(rerun_artifact["release_gate_rerun_ready"] is False, rerun_artifact)
    require(
        rerun_artifact["prerequisite_persistence_complete"] is False,
        rerun_artifact,
    )
    require(rerun_artifact["content_truth_validated"] is False, rerun_artifact)

    record = payload[
        "receipt_artifact_evidence_package_transition_seventh_step_release_gate_rerun_record"
    ]
    require(
        record["source_evidence_package_transition_sixth_step_release_gate_rerun_fingerprint"]
        == rerun["evidence_package_transition_sixth_step_release_gate_rerun_fingerprint"],
        record,
    )
    require(
        "artifact_content_present=true"
        in record["evidence_package_transition_seventh_step_release_gate_rerun_record_material"],
        record,
    )
    require(
        "receipt_hash_present=true"
        in record["evidence_package_transition_seventh_step_release_gate_rerun_record_material"],
        record,
    )
    require(record["current_stage"] == "release_gate_rerun_not_completed", record)
    require(record["artifact_content_present"] is True, record)
    require(record["receipt_hash_present"] is True, record)
    require(record["content_truth_validated"] is False, record)
    require(record["acceptance_recorded"] is False, record)
    require(record["approval_recorded"] is False, record)
    require(record["package_persisted"] is False, record)
    require(record["release_gate_rerun_complete"] is False, record)
    require(record["release_gate_rerun_record_ready"] is False, record)
    require(record["release_gate_rerun_recorded"] is False, record)
    require(record["present_release_gate_rerun_record_item_count"] == 0, record)
    require(record["missing_release_gate_rerun_record_item_count"] == 6, record)
    record_artifact = record["artifacts"][0]
    require(record_artifact["artifact_type"] == artifact_name, record_artifact)
    require(record_artifact["release_gate_rerun_record_ready"] is False, record_artifact)
    require(
        record_artifact["prerequisite_release_gate_rerun_complete"] is False,
        record_artifact,
    )
    require(record_artifact["content_truth_validated"] is False, record_artifact)

    readiness = payload["receipt_artifact_evidence_package_release_readiness"]
    require(
        readiness["source_evidence_package_transition_seventh_step_release_gate_rerun_record_fingerprint"]
        == record["evidence_package_transition_seventh_step_release_gate_rerun_record_fingerprint"],
        readiness,
    )
    require(
        "artifact_content_present=true"
        in readiness["evidence_package_release_readiness_material"],
        readiness,
    )
    require(
        "receipt_hash_present=true"
        in readiness["evidence_package_release_readiness_material"],
        readiness,
    )
    require(readiness["current_stage"] == "release_gate_rerun_not_completed", readiness)
    require(readiness["artifact_content_present"] is True, readiness)
    require(readiness["receipt_hash_present"] is True, readiness)
    require(readiness["content_truth_validated"] is False, readiness)
    require(readiness["acceptance_recorded"] is False, readiness)
    require(readiness["approval_recorded"] is False, readiness)
    require(readiness["package_persisted"] is False, readiness)
    require(readiness["release_gate_rerun_complete"] is False, readiness)
    require(readiness["release_gate_rerun_recorded"] is False, readiness)
    require(readiness["ready_release_readiness_artifact_count"] == 0, readiness)
    require(readiness["blocking_release_readiness_artifact_count"] == 1, readiness)
    require(readiness["package_ready"] is False, readiness)
    require(readiness["release_ready"] is False, readiness)
    require(readiness["release_allowed"] is False, readiness)
    readiness_artifact = readiness["artifacts"][0]
    require(readiness_artifact["artifact_type"] == artifact_name, readiness_artifact)
    require(readiness_artifact["release_ready"] is False, readiness_artifact)
    require(
        readiness_artifact["final_transition_step_complete"] is False,
        readiness_artifact,
    )
    require(readiness_artifact["content_truth_validated"] is False, readiness_artifact)


def assert_locally_truth_validated_progression(
    payload: dict[str, object],
    artifact_name: str,
) -> None:
    require(payload["content_truth_validation_claimed"] is True, payload)
    require(payload["selected_artifact_content_truth_validated_locally"] is True, payload)

    summary = payload["receipt_artifact_release_gate_summary"]
    require(summary["artifact_present_count"] == 1, summary)
    require(summary["artifact_missing_count"] == 0, summary)
    require(summary["artifact_ready_count"] == 0, summary)
    require(summary["receipt_hash_present_count"] == 1, summary)
    require("content_truth_validated=true" in summary["release_gate_summary_material"], summary)
    summary_artifact = summary["artifacts"][0]
    require(summary_artifact["artifact_type"] == artifact_name, summary_artifact)
    require(summary_artifact["present"] is True, summary_artifact)
    require(summary_artifact["receipt_hash_present"] is True, summary_artifact)
    require(summary_artifact["content_truth_validated"] is True, summary_artifact)
    require(summary_artifact["release_blocking"] is True, summary_artifact)

    status = payload["receipt_artifact_evidence_package_status"]
    require(status["current_package_status"] == "blocked_acceptance_not_completed", status)
    require(status["next_blocking_stage"] == "acceptance_not_completed", status)
    require(
        status["next_operator_step"]
        == "record_offline_operator_acceptance_for_truth_validated_artifact",
        status,
    )
    require(status["artifact_present_count"] == 1, status)
    require(status["artifact_missing_count"] == 0, status)
    require(status["receipt_hash_present_count"] == 1, status)
    require(
        "next_operator_step=record_offline_operator_acceptance_for_truth_validated_artifact"
        in status["evidence_package_status_material"],
        status,
    )
    status_artifact = status["artifacts"][0]
    require(status_artifact["artifact_type"] == artifact_name, status_artifact)
    require(status_artifact["artifact_content_present"] is True, status_artifact)
    require(status_artifact["receipt_hash_present"] is True, status_artifact)
    require(status_artifact["content_truth_validated"] is True, status_artifact)
    require(status_artifact["next_blocking_stage"] == "acceptance_not_completed", status_artifact)

    audit = payload["receipt_artifact_evidence_package_transition_audit"]
    require(
        audit["source_evidence_package_status_fingerprint"]
        == status["evidence_package_status_fingerprint"],
        audit,
    )
    require(audit["current_transition_state"] == "completed", audit)
    require(audit["source_package_status"] == "blocked_acceptance_not_completed", audit)
    require(audit["next_transition"] == "record_operator_acceptance_offline", audit)
    require(audit["completed_transition_count"] == 1, audit)
    require(audit["blocking_transition_count"] == 0, audit)
    transition = audit["transitions"][0]
    require(transition["artifact_type"] == artifact_name, transition)
    require(transition["current_stage"] == "truth_validation_completed", transition)
    require(transition["next_stage"] == "acceptance_not_completed", transition)
    require(transition["artifact_content_present"] is True, transition)
    require(transition["receipt_hash_present"] is True, transition)
    require(transition["content_truth_validated"] is True, transition)
    require(transition["transition_completed"] is True, transition)

    sequence = payload["receipt_artifact_evidence_package_transition_sequence_guard"]
    require(
        sequence["source_evidence_package_transition_audit_fingerprint"]
        == audit["evidence_package_transition_audit_fingerprint"],
        sequence,
    )
    require(sequence["current_sequence_state"] == "blocked", sequence)
    require(sequence["first_blocking_step"] == "record_operator_acceptance_offline", sequence)
    require(sequence["current_stage"] == "acceptance_not_completed", sequence)
    require(sequence["allowed_next_stage"] == "approval_not_completed", sequence)
    require(sequence["completed_step_count"] == 2, sequence)
    require(sequence["blocking_step_count"] == 1, sequence)
    require(sequence["allowed_sequence"][0]["completed"] is True, sequence)
    require(sequence["allowed_sequence"][1]["completed"] is True, sequence)
    require(sequence["allowed_sequence"][2]["blocking"] is True, sequence)
    sequence_artifact = sequence["artifacts"][0]
    require(sequence_artifact["artifact_type"] == artifact_name, sequence_artifact)
    require(sequence_artifact["current_stage"] == "acceptance_not_completed", sequence_artifact)
    require(
        sequence_artifact["first_blocking_step"] == "record_operator_acceptance_offline",
        sequence_artifact,
    )
    require(sequence_artifact["allowed_next_stage"] == "approval_not_completed", sequence_artifact)
    require(sequence_artifact["artifact_content_present"] is True, sequence_artifact)
    require(sequence_artifact["receipt_hash_present"] is True, sequence_artifact)
    require(sequence_artifact["content_truth_validated"] is True, sequence_artifact)

    handoff = payload["receipt_artifact_evidence_package_transition_first_step_handoff"]
    require(
        handoff["source_evidence_package_transition_sequence_guard_fingerprint"]
        == sequence["evidence_package_transition_sequence_guard_fingerprint"],
        handoff,
    )
    require(
        handoff["current_stage"]
        == "artifact_content_and_receipt_hash_prepared_for_offline_review",
        handoff,
    )
    require(handoff["handoff_ready"] is True, handoff)
    require(handoff["handoff_complete"] is True, handoff)
    require(handoff["present_handoff_item_count"] == 6, handoff)
    require(handoff["missing_handoff_item_count"] == 0, handoff)
    handoff_artifact = handoff["artifacts"][0]
    require(handoff_artifact["artifact_type"] == artifact_name, handoff_artifact)
    require(handoff_artifact["handoff_ready"] is True, handoff_artifact)
    require(handoff_artifact["artifact_content_present"] is True, handoff_artifact)
    require(handoff_artifact["receipt_hash_present"] is True, handoff_artifact)

    truth = payload["receipt_artifact_evidence_package_transition_second_step_truth_validation"]
    require(
        truth["source_evidence_package_transition_first_step_handoff_fingerprint"]
        == handoff["evidence_package_transition_first_step_handoff_fingerprint"],
        truth,
    )
    require(truth["current_stage"] == "acceptance_not_completed", truth)
    require(truth["prerequisite_first_step_handoff_complete"] is True, truth)
    require(truth["artifact_content_present"] is True, truth)
    require(truth["receipt_hash_present"] is True, truth)
    require(truth["truth_validation_ready"] is True, truth)
    require(truth["truth_validation_complete"] is True, truth)
    require(truth["present_truth_validation_item_count"] == 6, truth)
    require(truth["missing_truth_validation_item_count"] == 0, truth)
    for item in truth["truth_validation_items"]:
        require(item["present"] is True, item)
        require(item["blocking"] is False, item)
    truth_artifact = truth["artifacts"][0]
    require(truth_artifact["artifact_type"] == artifact_name, truth_artifact)
    require(truth_artifact["truth_validation_ready"] is True, truth_artifact)
    require(truth_artifact["first_step_handoff_complete"] is True, truth_artifact)
    require(truth_artifact["artifact_content_present"] is True, truth_artifact)
    require(truth_artifact["receipt_hash_present"] is True, truth_artifact)
    require(truth_artifact["content_truth_validated"] is True, truth_artifact)

    acceptance = payload["receipt_artifact_evidence_package_transition_third_step_acceptance"]
    require(
        acceptance["source_evidence_package_transition_second_step_truth_validation_fingerprint"]
        == truth["evidence_package_transition_second_step_truth_validation_fingerprint"],
        acceptance,
    )
    require(acceptance["current_stage"] == "acceptance_not_completed", acceptance)
    require(acceptance["prerequisite_truth_validation_complete"] is True, acceptance)
    require(acceptance["artifact_content_present"] is True, acceptance)
    require(acceptance["receipt_hash_present"] is True, acceptance)
    require(acceptance["content_truth_validated"] is True, acceptance)
    require(acceptance["acceptance_ready"] is False, acceptance)
    require(acceptance["acceptance_recorded"] is False, acceptance)
    require(acceptance["present_acceptance_item_count"] == 2, acceptance)
    require(acceptance["missing_acceptance_item_count"] == 4, acceptance)
    for index, item in enumerate(acceptance["acceptance_items"]):
        if index < 2:
            require(item["present"] is True, item)
            require(item["blocking"] is False, item)
        else:
            require(item["present"] is False, item)
            require(item["blocking"] is True, item)
    acceptance_artifact = acceptance["artifacts"][0]
    require(acceptance_artifact["artifact_type"] == artifact_name, acceptance_artifact)
    require(acceptance_artifact["prerequisite_truth_validation_complete"] is True, acceptance_artifact)
    require(acceptance_artifact["content_truth_validated"] is True, acceptance_artifact)

    approval = payload["receipt_artifact_evidence_package_transition_fourth_step_approval"]
    require(
        approval["source_evidence_package_transition_third_step_acceptance_fingerprint"]
        == acceptance["evidence_package_transition_third_step_acceptance_fingerprint"],
        approval,
    )
    require(approval["current_stage"] == "acceptance_not_completed", approval)
    require(approval["artifact_content_present"] is True, approval)
    require(approval["receipt_hash_present"] is True, approval)
    require(approval["content_truth_validated"] is True, approval)
    require(approval["approval_ready"] is False, approval)
    require(approval["approval_recorded"] is False, approval)
    approval_artifact = approval["artifacts"][0]
    require(approval_artifact["artifact_type"] == artifact_name, approval_artifact)
    require(approval_artifact["content_truth_validated"] is True, approval_artifact)

    persistence = payload["receipt_artifact_evidence_package_transition_fifth_step_persistence"]
    require(
        persistence["source_evidence_package_transition_fourth_step_approval_fingerprint"]
        == approval["evidence_package_transition_fourth_step_approval_fingerprint"],
        persistence,
    )
    require(persistence["current_stage"] == "approval_not_completed", persistence)
    require(persistence["artifact_content_present"] is True, persistence)
    require(persistence["receipt_hash_present"] is True, persistence)
    require(persistence["content_truth_validated"] is True, persistence)
    require(persistence["persistence_ready"] is False, persistence)
    persistence_artifact = persistence["artifacts"][0]
    require(persistence_artifact["artifact_type"] == artifact_name, persistence_artifact)
    require(persistence_artifact["content_truth_validated"] is True, persistence_artifact)

    rerun = payload["receipt_artifact_evidence_package_transition_sixth_step_release_gate_rerun"]
    require(
        rerun["source_evidence_package_transition_fifth_step_persistence_fingerprint"]
        == persistence["evidence_package_transition_fifth_step_persistence_fingerprint"],
        rerun,
    )
    require(rerun["current_stage"] == "persistence_not_completed", rerun)
    require(rerun["artifact_content_present"] is True, rerun)
    require(rerun["receipt_hash_present"] is True, rerun)
    require(rerun["content_truth_validated"] is True, rerun)
    rerun_artifact = rerun["artifacts"][0]
    require(rerun_artifact["artifact_type"] == artifact_name, rerun_artifact)
    require(rerun_artifact["content_truth_validated"] is True, rerun_artifact)

    record = payload[
        "receipt_artifact_evidence_package_transition_seventh_step_release_gate_rerun_record"
    ]
    require(
        record["source_evidence_package_transition_sixth_step_release_gate_rerun_fingerprint"]
        == rerun["evidence_package_transition_sixth_step_release_gate_rerun_fingerprint"],
        record,
    )
    require(record["current_stage"] == "release_gate_rerun_not_completed", record)
    require(record["artifact_content_present"] is True, record)
    require(record["receipt_hash_present"] is True, record)
    require(record["content_truth_validated"] is True, record)
    record_artifact = record["artifacts"][0]
    require(record_artifact["artifact_type"] == artifact_name, record_artifact)
    require(record_artifact["content_truth_validated"] is True, record_artifact)

    readiness = payload["receipt_artifact_evidence_package_release_readiness"]
    require(
        readiness["source_evidence_package_transition_seventh_step_release_gate_rerun_record_fingerprint"]
        == record["evidence_package_transition_seventh_step_release_gate_rerun_record_fingerprint"],
        readiness,
    )
    require(readiness["current_stage"] == "release_gate_rerun_not_completed", readiness)
    require(readiness["artifact_content_present"] is True, readiness)
    require(readiness["receipt_hash_present"] is True, readiness)
    require(readiness["content_truth_validated"] is True, readiness)
    require(readiness["ready_release_readiness_artifact_count"] == 0, readiness)
    require(readiness["blocking_release_readiness_artifact_count"] == 1, readiness)
    readiness_artifact = readiness["artifacts"][0]
    require(readiness_artifact["artifact_type"] == artifact_name, readiness_artifact)
    require(readiness_artifact["content_truth_validated"] is True, readiness_artifact)


def assert_locally_accepted_progression(
    payload: dict[str, object],
    artifact_name: str,
) -> None:
    require(payload["content_truth_validation_claimed"] is True, payload)
    require(payload["acceptance_recorded_claimed"] is True, payload)
    require(payload["selected_artifact_content_truth_validated_locally"] is True, payload)
    require(payload["selected_artifact_acceptance_recorded_locally"] is True, payload)
    require(payload["accepted"] is True, payload)

    summary = payload["receipt_artifact_release_gate_summary"]
    require(summary["artifact_present_count"] == 1, summary)
    require(summary["artifact_missing_count"] == 0, summary)
    require(summary["artifact_ready_count"] == 0, summary)
    require(summary["receipt_hash_present_count"] == 1, summary)
    require("accepted=true" in summary["release_gate_summary_material"], summary)
    summary_artifact = summary["artifacts"][0]
    require(summary_artifact["artifact_type"] == artifact_name, summary_artifact)
    require(summary_artifact["present"] is True, summary_artifact)
    require(summary_artifact["receipt_hash_present"] is True, summary_artifact)
    require(summary_artifact["content_truth_validated"] is True, summary_artifact)
    require(summary_artifact["accepted"] is True, summary_artifact)
    require(summary_artifact["release_blocking"] is True, summary_artifact)

    status = payload["receipt_artifact_evidence_package_status"]
    require(status["current_package_status"] == "blocked_approval_not_completed", status)
    require(status["next_blocking_stage"] == "approval_not_completed", status)
    require(
        status["next_operator_step"]
        == "record_offline_operator_approval_for_accepted_artifact",
        status,
    )
    require(status["artifact_present_count"] == 1, status)
    require(status["artifact_missing_count"] == 0, status)
    require(status["receipt_hash_present_count"] == 1, status)
    require(status["accepted_artifact_count"] == 1, status)
    require(
        "next_operator_step=record_offline_operator_approval_for_accepted_artifact"
        in status["evidence_package_status_material"],
        status,
    )
    status_artifact = status["artifacts"][0]
    require(status_artifact["artifact_type"] == artifact_name, status_artifact)
    require(status_artifact["artifact_content_present"] is True, status_artifact)
    require(status_artifact["receipt_hash_present"] is True, status_artifact)
    require(status_artifact["content_truth_validated"] is True, status_artifact)
    require(status_artifact["accepted"] is True, status_artifact)
    require(status_artifact["next_blocking_stage"] == "approval_not_completed", status_artifact)

    audit = payload["receipt_artifact_evidence_package_transition_audit"]
    require(
        audit["source_evidence_package_status_fingerprint"]
        == status["evidence_package_status_fingerprint"],
        audit,
    )
    require(audit["current_transition_state"] == "completed", audit)
    require(audit["source_package_status"] == "blocked_approval_not_completed", audit)
    require(audit["next_transition"] == "record_operator_approval_offline", audit)
    require(audit["completed_transition_count"] == 1, audit)
    require(audit["blocking_transition_count"] == 0, audit)
    transition = audit["transitions"][0]
    require(transition["artifact_type"] == artifact_name, transition)
    require(transition["current_stage"] == "acceptance_completed", transition)
    require(transition["next_stage"] == "approval_not_completed", transition)
    require(transition["artifact_content_present"] is True, transition)
    require(transition["receipt_hash_present"] is True, transition)
    require(transition["content_truth_validated"] is True, transition)
    require(transition["accepted"] is True, transition)
    require(transition["transition_completed"] is True, transition)

    sequence = payload["receipt_artifact_evidence_package_transition_sequence_guard"]
    require(
        sequence["source_evidence_package_transition_audit_fingerprint"]
        == audit["evidence_package_transition_audit_fingerprint"],
        sequence,
    )
    require(sequence["current_sequence_state"] == "blocked", sequence)
    require(sequence["first_blocking_step"] == "record_operator_approval_offline", sequence)
    require(sequence["current_stage"] == "approval_not_completed", sequence)
    require(sequence["allowed_next_stage"] == "persistence_not_completed", sequence)
    require(sequence["completed_step_count"] == 3, sequence)
    require(sequence["blocking_step_count"] == 1, sequence)
    require(sequence["allowed_sequence"][0]["completed"] is True, sequence)
    require(sequence["allowed_sequence"][1]["completed"] is True, sequence)
    require(sequence["allowed_sequence"][2]["completed"] is True, sequence)
    require(sequence["allowed_sequence"][3]["blocking"] is True, sequence)
    sequence_artifact = sequence["artifacts"][0]
    require(sequence_artifact["artifact_type"] == artifact_name, sequence_artifact)
    require(sequence_artifact["current_stage"] == "approval_not_completed", sequence_artifact)
    require(
        sequence_artifact["first_blocking_step"] == "record_operator_approval_offline",
        sequence_artifact,
    )
    require(
        sequence_artifact["allowed_next_stage"] == "persistence_not_completed",
        sequence_artifact,
    )
    require(sequence_artifact["artifact_content_present"] is True, sequence_artifact)
    require(sequence_artifact["receipt_hash_present"] is True, sequence_artifact)
    require(sequence_artifact["content_truth_validated"] is True, sequence_artifact)
    require(sequence_artifact["accepted"] is True, sequence_artifact)

    truth = payload["receipt_artifact_evidence_package_transition_second_step_truth_validation"]
    require(
        truth["source_evidence_package_transition_first_step_handoff_fingerprint"]
        == payload["receipt_artifact_evidence_package_transition_first_step_handoff"][
            "evidence_package_transition_first_step_handoff_fingerprint"
        ],
        truth,
    )
    require(truth["truth_validation_ready"] is True, truth)
    require(truth["truth_validation_complete"] is True, truth)
    require(truth["present_truth_validation_item_count"] == 6, truth)
    require(truth["missing_truth_validation_item_count"] == 0, truth)
    truth_artifact = truth["artifacts"][0]
    require(truth_artifact["artifact_type"] == artifact_name, truth_artifact)
    require(truth_artifact["content_truth_validated"] is True, truth_artifact)

    acceptance = payload["receipt_artifact_evidence_package_transition_third_step_acceptance"]
    require(
        acceptance["source_evidence_package_transition_second_step_truth_validation_fingerprint"]
        == truth["evidence_package_transition_second_step_truth_validation_fingerprint"],
        acceptance,
    )
    require(acceptance["current_stage"] == "approval_not_completed", acceptance)
    require(acceptance["prerequisite_truth_validation_complete"] is True, acceptance)
    require(acceptance["artifact_content_present"] is True, acceptance)
    require(acceptance["receipt_hash_present"] is True, acceptance)
    require(acceptance["content_truth_validated"] is True, acceptance)
    require(acceptance["acceptance_ready"] is True, acceptance)
    require(acceptance["acceptance_recorded"] is True, acceptance)
    require(acceptance["present_acceptance_item_count"] == 6, acceptance)
    require(acceptance["missing_acceptance_item_count"] == 0, acceptance)
    for item in acceptance["acceptance_items"]:
        require(item["present"] is True, item)
        require(item["blocking"] is False, item)
    acceptance_artifact = acceptance["artifacts"][0]
    require(acceptance_artifact["artifact_type"] == artifact_name, acceptance_artifact)
    require(
        acceptance_artifact["prerequisite_truth_validation_complete"] is True,
        acceptance_artifact,
    )
    require(acceptance_artifact["content_truth_validated"] is True, acceptance_artifact)
    require(acceptance_artifact["acceptance_ready"] is True, acceptance_artifact)
    require(acceptance_artifact["accepted"] is True, acceptance_artifact)

    approval = payload["receipt_artifact_evidence_package_transition_fourth_step_approval"]
    require(
        approval["source_evidence_package_transition_third_step_acceptance_fingerprint"]
        == acceptance["evidence_package_transition_third_step_acceptance_fingerprint"],
        approval,
    )
    require(approval["current_stage"] == "approval_not_completed", approval)
    require(approval["prerequisite_acceptance_complete"] is True, approval)
    require(approval["artifact_content_present"] is True, approval)
    require(approval["receipt_hash_present"] is True, approval)
    require(approval["content_truth_validated"] is True, approval)
    require(approval["acceptance_recorded"] is True, approval)
    require(approval["approval_ready"] is False, approval)
    require(approval["approval_recorded"] is False, approval)
    require(approval["present_approval_item_count"] == 2, approval)
    require(approval["missing_approval_item_count"] == 4, approval)
    approval_artifact = approval["artifacts"][0]
    require(approval_artifact["artifact_type"] == artifact_name, approval_artifact)
    require(
        approval_artifact["prerequisite_acceptance_complete"] is True,
        approval_artifact,
    )
    require(approval_artifact["content_truth_validated"] is True, approval_artifact)
    require(approval_artifact["accepted"] is True, approval_artifact)

    persistence = payload["receipt_artifact_evidence_package_transition_fifth_step_persistence"]
    require(
        persistence["source_evidence_package_transition_fourth_step_approval_fingerprint"]
        == approval["evidence_package_transition_fourth_step_approval_fingerprint"],
        persistence,
    )
    require(persistence["current_stage"] == "approval_not_completed", persistence)
    require(persistence["artifact_content_present"] is True, persistence)
    require(persistence["receipt_hash_present"] is True, persistence)
    require(persistence["content_truth_validated"] is True, persistence)
    require(persistence["acceptance_recorded"] is True, persistence)
    require(persistence["prerequisite_approval_complete"] is False, persistence)
    require(persistence["persistence_ready"] is False, persistence)
    require(persistence["present_persistence_item_count"] == 0, persistence)
    persistence_artifact = persistence["artifacts"][0]
    require(persistence_artifact["artifact_type"] == artifact_name, persistence_artifact)
    require(persistence_artifact["content_truth_validated"] is True, persistence_artifact)
    require(persistence_artifact["accepted"] is True, persistence_artifact)

    rerun = payload["receipt_artifact_evidence_package_transition_sixth_step_release_gate_rerun"]
    require(
        rerun["source_evidence_package_transition_fifth_step_persistence_fingerprint"]
        == persistence["evidence_package_transition_fifth_step_persistence_fingerprint"],
        rerun,
    )
    require(rerun["current_stage"] == "persistence_not_completed", rerun)
    require(rerun["artifact_content_present"] is True, rerun)
    require(rerun["receipt_hash_present"] is True, rerun)
    require(rerun["content_truth_validated"] is True, rerun)
    require(rerun["acceptance_recorded"] is True, rerun)
    require(rerun["prerequisite_persistence_complete"] is False, rerun)
    require(rerun["release_gate_rerun_ready"] is False, rerun)
    require(rerun["present_release_gate_rerun_item_count"] == 0, rerun)
    rerun_artifact = rerun["artifacts"][0]
    require(rerun_artifact["artifact_type"] == artifact_name, rerun_artifact)
    require(rerun_artifact["content_truth_validated"] is True, rerun_artifact)
    require(rerun_artifact["accepted"] is True, rerun_artifact)

    record = payload[
        "receipt_artifact_evidence_package_transition_seventh_step_release_gate_rerun_record"
    ]
    require(
        record["source_evidence_package_transition_sixth_step_release_gate_rerun_fingerprint"]
        == rerun["evidence_package_transition_sixth_step_release_gate_rerun_fingerprint"],
        record,
    )
    require(record["current_stage"] == "release_gate_rerun_not_completed", record)
    require(record["artifact_content_present"] is True, record)
    require(record["receipt_hash_present"] is True, record)
    require(record["content_truth_validated"] is True, record)
    require(record["acceptance_recorded"] is True, record)
    require(record["prerequisite_release_gate_rerun_complete"] is False, record)
    require(record["release_gate_rerun_record_ready"] is False, record)
    require(record["present_release_gate_rerun_record_item_count"] == 0, record)
    record_artifact = record["artifacts"][0]
    require(record_artifact["artifact_type"] == artifact_name, record_artifact)
    require(record_artifact["content_truth_validated"] is True, record_artifact)
    require(record_artifact["accepted"] is True, record_artifact)

    readiness = payload["receipt_artifact_evidence_package_release_readiness"]
    require(
        readiness["source_evidence_package_transition_seventh_step_release_gate_rerun_record_fingerprint"]
        == record["evidence_package_transition_seventh_step_release_gate_rerun_record_fingerprint"],
        readiness,
    )
    require(readiness["current_stage"] == "release_gate_rerun_not_completed", readiness)
    require(readiness["artifact_content_present"] is True, readiness)
    require(readiness["receipt_hash_present"] is True, readiness)
    require(readiness["content_truth_validated"] is True, readiness)
    require(readiness["acceptance_recorded"] is True, readiness)
    require(readiness["ready_release_readiness_artifact_count"] == 0, readiness)
    require(readiness["blocking_release_readiness_artifact_count"] == 1, readiness)
    readiness_artifact = readiness["artifacts"][0]
    require(readiness_artifact["artifact_type"] == artifact_name, readiness_artifact)
    require(readiness_artifact["content_truth_validated"] is True, readiness_artifact)
    require(readiness_artifact["accepted"] is True, readiness_artifact)


def assert_locally_approved_progression(
    payload: dict[str, object],
    artifact_name: str,
) -> None:
    require(payload["content_truth_validation_claimed"] is True, payload)
    require(payload["acceptance_recorded_claimed"] is True, payload)
    require(payload["approval_recorded_claimed"] is True, payload)
    require(payload["selected_artifact_content_truth_validated_locally"] is True, payload)
    require(payload["selected_artifact_acceptance_recorded_locally"] is True, payload)
    require(payload["selected_artifact_approval_recorded_locally"] is True, payload)
    require(payload["accepted"] is True, payload)
    require(payload["approved"] is True, payload)

    summary = payload["receipt_artifact_release_gate_summary"]
    require("approved=true" in summary["release_gate_summary_material"], summary)
    summary_artifact = summary["artifacts"][0]
    require(summary_artifact["artifact_type"] == artifact_name, summary_artifact)
    require(summary_artifact["present"] is True, summary_artifact)
    require(summary_artifact["receipt_hash_present"] is True, summary_artifact)
    require(summary_artifact["content_truth_validated"] is True, summary_artifact)
    require(summary_artifact["accepted"] is True, summary_artifact)
    require(summary_artifact["approved"] is True, summary_artifact)

    status = payload["receipt_artifact_evidence_package_status"]
    require(status["current_package_status"] == "blocked_persistence_not_completed", status)
    require(status["next_blocking_stage"] == "persistence_not_completed", status)
    require(status["next_operator_step"] == "persist_offline_approved_receipt_package", status)
    require(status["accepted_artifact_count"] == 1, status)
    require(status["approved_artifact_count"] == 1, status)
    require(
        "next_operator_step=persist_offline_approved_receipt_package"
        in status["evidence_package_status_material"],
        status,
    )
    status_artifact = status["artifacts"][0]
    require(status_artifact["artifact_type"] == artifact_name, status_artifact)
    require(status_artifact["content_truth_validated"] is True, status_artifact)
    require(status_artifact["accepted"] is True, status_artifact)
    require(status_artifact["approved"] is True, status_artifact)
    require(
        status_artifact["next_blocking_stage"] == "persistence_not_completed",
        status_artifact,
    )

    audit = payload["receipt_artifact_evidence_package_transition_audit"]
    require(
        audit["source_evidence_package_status_fingerprint"]
        == status["evidence_package_status_fingerprint"],
        audit,
    )
    require(audit["source_package_status"] == "blocked_persistence_not_completed", audit)
    require(audit["next_transition"] == "persist_approved_receipt_package_offline", audit)
    transition = audit["transitions"][0]
    require(transition["artifact_type"] == artifact_name, transition)
    require(transition["current_stage"] == "approval_completed", transition)
    require(transition["next_stage"] == "persistence_not_completed", transition)
    require(transition["accepted"] is True, transition)
    require(transition["approved"] is True, transition)

    sequence = payload["receipt_artifact_evidence_package_transition_sequence_guard"]
    require(
        sequence["source_evidence_package_transition_audit_fingerprint"]
        == audit["evidence_package_transition_audit_fingerprint"],
        sequence,
    )
    require(
        sequence["first_blocking_step"] == "persist_approved_receipt_package_offline",
        sequence,
    )
    require(sequence["current_stage"] == "persistence_not_completed", sequence)
    require(sequence["allowed_next_stage"] == "release_gate_rerun_not_completed", sequence)
    require(sequence["completed_step_count"] == 4, sequence)
    require(sequence["blocking_step_count"] == 1, sequence)
    require(sequence["allowed_sequence"][0]["completed"] is True, sequence)
    require(sequence["allowed_sequence"][1]["completed"] is True, sequence)
    require(sequence["allowed_sequence"][2]["completed"] is True, sequence)
    require(sequence["allowed_sequence"][3]["completed"] is True, sequence)
    require(sequence["allowed_sequence"][4]["blocking"] is True, sequence)
    sequence_artifact = sequence["artifacts"][0]
    require(sequence_artifact["artifact_type"] == artifact_name, sequence_artifact)
    require(sequence_artifact["current_stage"] == "persistence_not_completed", sequence_artifact)
    require(
        sequence_artifact["first_blocking_step"] == "persist_approved_receipt_package_offline",
        sequence_artifact,
    )
    require(
        sequence_artifact["allowed_next_stage"] == "release_gate_rerun_not_completed",
        sequence_artifact,
    )
    require(sequence_artifact["accepted"] is True, sequence_artifact)
    require(sequence_artifact["approved"] is True, sequence_artifact)

    handoff = payload["receipt_artifact_evidence_package_transition_first_step_handoff"]
    require(
        handoff["source_evidence_package_transition_sequence_guard_fingerprint"]
        == sequence["evidence_package_transition_sequence_guard_fingerprint"],
        handoff,
    )
    handoff_artifact = handoff["artifacts"][0]
    require(handoff_artifact["artifact_type"] == artifact_name, handoff_artifact)
    require(handoff_artifact["accepted"] is True, handoff_artifact)
    require(handoff_artifact["approved"] is True, handoff_artifact)

    truth = payload["receipt_artifact_evidence_package_transition_second_step_truth_validation"]
    require(
        truth["source_evidence_package_transition_first_step_handoff_fingerprint"]
        == handoff["evidence_package_transition_first_step_handoff_fingerprint"],
        truth,
    )
    require(truth["truth_validation_ready"] is True, truth)
    require(truth["truth_validation_complete"] is True, truth)
    truth_artifact = truth["artifacts"][0]
    require(truth_artifact["artifact_type"] == artifact_name, truth_artifact)
    require(truth_artifact["accepted"] is True, truth_artifact)
    require(truth_artifact["approved"] is True, truth_artifact)

    acceptance = payload["receipt_artifact_evidence_package_transition_third_step_acceptance"]
    require(
        acceptance["source_evidence_package_transition_second_step_truth_validation_fingerprint"]
        == truth["evidence_package_transition_second_step_truth_validation_fingerprint"],
        acceptance,
    )
    require(acceptance["current_stage"] == "persistence_not_completed", acceptance)
    require(acceptance["acceptance_ready"] is True, acceptance)
    require(acceptance["acceptance_recorded"] is True, acceptance)
    acceptance_artifact = acceptance["artifacts"][0]
    require(acceptance_artifact["artifact_type"] == artifact_name, acceptance_artifact)
    require(acceptance_artifact["accepted"] is True, acceptance_artifact)
    require(acceptance_artifact["approved"] is True, acceptance_artifact)

    approval = payload["receipt_artifact_evidence_package_transition_fourth_step_approval"]
    require(
        approval["source_evidence_package_transition_third_step_acceptance_fingerprint"]
        == acceptance["evidence_package_transition_third_step_acceptance_fingerprint"],
        approval,
    )
    require(approval["current_stage"] == "persistence_not_completed", approval)
    require(approval["prerequisite_acceptance_complete"] is True, approval)
    require(approval["acceptance_recorded"] is True, approval)
    require(approval["approval_ready"] is True, approval)
    require(approval["approval_recorded"] is True, approval)
    require(approval["present_approval_item_count"] == 6, approval)
    require(approval["missing_approval_item_count"] == 0, approval)
    for item in approval["approval_items"]:
        require(item["present"] is True, item)
        require(item["blocking"] is False, item)
    approval_artifact = approval["artifacts"][0]
    require(approval_artifact["artifact_type"] == artifact_name, approval_artifact)
    require(approval_artifact["accepted"] is True, approval_artifact)
    require(approval_artifact["approved"] is True, approval_artifact)
    require(approval_artifact["approval_ready"] is True, approval_artifact)

    persistence = payload["receipt_artifact_evidence_package_transition_fifth_step_persistence"]
    require(
        persistence["source_evidence_package_transition_fourth_step_approval_fingerprint"]
        == approval["evidence_package_transition_fourth_step_approval_fingerprint"],
        persistence,
    )
    require(persistence["current_stage"] == "persistence_not_completed", persistence)
    require(persistence["prerequisite_approval_complete"] is True, persistence)
    require(persistence["acceptance_recorded"] is True, persistence)
    require(persistence["approval_recorded"] is True, persistence)
    require(persistence["present_persistence_item_count"] == 2, persistence)
    require(persistence["missing_persistence_item_count"] == 4, persistence)
    require(persistence["persistence_items"][0]["present"] is True, persistence)
    require(persistence["persistence_items"][1]["present"] is True, persistence)
    require(persistence["persistence_items"][2]["blocking"] is True, persistence)
    persistence_artifact = persistence["artifacts"][0]
    require(persistence_artifact["artifact_type"] == artifact_name, persistence_artifact)
    require(persistence_artifact["accepted"] is True, persistence_artifact)
    require(persistence_artifact["approved"] is True, persistence_artifact)
    require(
        persistence_artifact["prerequisite_approval_complete"] is True,
        persistence_artifact,
    )

    rerun = payload["receipt_artifact_evidence_package_transition_sixth_step_release_gate_rerun"]
    require(
        rerun["source_evidence_package_transition_fifth_step_persistence_fingerprint"]
        == persistence["evidence_package_transition_fifth_step_persistence_fingerprint"],
        rerun,
    )
    require(rerun["current_stage"] == "persistence_not_completed", rerun)
    require(rerun["approval_recorded"] is True, rerun)
    rerun_artifact = rerun["artifacts"][0]
    require(rerun_artifact["artifact_type"] == artifact_name, rerun_artifact)
    require(rerun_artifact["accepted"] is True, rerun_artifact)
    require(rerun_artifact["approved"] is True, rerun_artifact)

    record = payload[
        "receipt_artifact_evidence_package_transition_seventh_step_release_gate_rerun_record"
    ]
    require(
        record["source_evidence_package_transition_sixth_step_release_gate_rerun_fingerprint"]
        == rerun["evidence_package_transition_sixth_step_release_gate_rerun_fingerprint"],
        record,
    )
    require(record["current_stage"] == "release_gate_rerun_not_completed", record)
    require(record["approval_recorded"] is True, record)
    record_artifact = record["artifacts"][0]
    require(record_artifact["artifact_type"] == artifact_name, record_artifact)
    require(record_artifact["accepted"] is True, record_artifact)
    require(record_artifact["approved"] is True, record_artifact)

    readiness = payload["receipt_artifact_evidence_package_release_readiness"]
    require(
        readiness["source_evidence_package_transition_seventh_step_release_gate_rerun_record_fingerprint"]
        == record["evidence_package_transition_seventh_step_release_gate_rerun_record_fingerprint"],
        readiness,
    )
    require(readiness["current_stage"] == "release_gate_rerun_not_completed", readiness)
    require(readiness["approval_recorded"] is True, readiness)
    require(readiness["ready_release_readiness_artifact_count"] == 0, readiness)
    require(readiness["blocking_release_readiness_artifact_count"] == 1, readiness)
    readiness_artifact = readiness["artifacts"][0]
    require(readiness_artifact["artifact_type"] == artifact_name, readiness_artifact)
    require(readiness_artifact["accepted"] is True, readiness_artifact)
    require(readiness_artifact["approved"] is True, readiness_artifact)


def assert_locally_persisted_progression(
    payload: dict[str, object],
    artifact_name: str,
) -> None:
    require(payload["content_truth_validation_claimed"] is True, payload)
    require(payload["acceptance_recorded_claimed"] is True, payload)
    require(payload["approval_recorded_claimed"] is True, payload)
    require(payload["package_persisted_claimed"] is True, payload)
    require(payload["selected_artifact_content_truth_validated_locally"] is True, payload)
    require(payload["selected_artifact_acceptance_recorded_locally"] is True, payload)
    require(payload["selected_artifact_approval_recorded_locally"] is True, payload)
    require(payload["selected_artifact_package_persisted_locally"] is True, payload)
    require(payload["accepted"] is True, payload)
    require(payload["approved"] is True, payload)
    require(payload["persisted"] is True, payload)

    summary = payload["receipt_artifact_release_gate_summary"]
    require("persisted=true" in summary["release_gate_summary_material"], summary)
    summary_artifact = summary["artifacts"][0]
    require(summary_artifact["artifact_type"] == artifact_name, summary_artifact)
    require(summary_artifact["present"] is True, summary_artifact)
    require(summary_artifact["receipt_hash_present"] is True, summary_artifact)
    require(summary_artifact["content_truth_validated"] is True, summary_artifact)
    require(summary_artifact["accepted"] is True, summary_artifact)
    require(summary_artifact["approved"] is True, summary_artifact)
    require(summary_artifact["persisted"] is True, summary_artifact)
    require(summary_artifact["release_blocking"] is True, summary_artifact)

    status = payload["receipt_artifact_evidence_package_status"]
    require(
        status["current_package_status"] == "blocked_release_gate_rerun_not_completed",
        status,
    )
    require(status["next_blocking_stage"] == "release_gate_rerun_not_completed", status)
    require(
        status["next_operator_step"]
        == "rerun_offline_release_gate_summary_for_persisted_package",
        status,
    )
    require(status["accepted_artifact_count"] == 1, status)
    require(status["approved_artifact_count"] == 1, status)
    require(status["persisted_artifact_count"] == 1, status)
    require("persisted=true" in status["evidence_package_status_material"], status)
    status_artifact = status["artifacts"][0]
    require(status_artifact["artifact_type"] == artifact_name, status_artifact)
    require(status_artifact["artifact_content_present"] is True, status_artifact)
    require(status_artifact["receipt_hash_present"] is True, status_artifact)
    require(status_artifact["content_truth_validated"] is True, status_artifact)
    require(status_artifact["accepted"] is True, status_artifact)
    require(status_artifact["approved"] is True, status_artifact)
    require(status_artifact["persisted"] is True, status_artifact)
    require(
        status_artifact["next_blocking_stage"] == "release_gate_rerun_not_completed",
        status_artifact,
    )

    audit = payload["receipt_artifact_evidence_package_transition_audit"]
    require(
        audit["source_evidence_package_status_fingerprint"]
        == status["evidence_package_status_fingerprint"],
        audit,
    )
    require(
        audit["source_package_status"] == "blocked_release_gate_rerun_not_completed",
        audit,
    )
    require(audit["next_transition"] == "rerun_release_gate_summary_offline", audit)
    transition = audit["transitions"][0]
    require(transition["artifact_type"] == artifact_name, transition)
    require(transition["current_stage"] == "persistence_completed", transition)
    require(transition["next_stage"] == "release_gate_rerun_not_completed", transition)
    require(transition["accepted"] is True, transition)
    require(transition["approved"] is True, transition)
    require(transition["persisted"] is True, transition)
    require(transition["transition_completed"] is True, transition)

    sequence = payload["receipt_artifact_evidence_package_transition_sequence_guard"]
    require(
        sequence["source_evidence_package_transition_audit_fingerprint"]
        == audit["evidence_package_transition_audit_fingerprint"],
        sequence,
    )
    require(
        sequence["first_blocking_step"] == "rerun_release_gate_summary_offline",
        sequence,
    )
    require(sequence["current_stage"] == "release_gate_rerun_not_completed", sequence)
    require(
        sequence["allowed_next_stage"] == "release_gate_rerun_record_not_completed",
        sequence,
    )
    require(sequence["completed_step_count"] == 5, sequence)
    require(sequence["blocking_step_count"] == 1, sequence)
    require(sequence["allowed_sequence"][0]["completed"] is True, sequence)
    require(sequence["allowed_sequence"][1]["completed"] is True, sequence)
    require(sequence["allowed_sequence"][2]["completed"] is True, sequence)
    require(sequence["allowed_sequence"][3]["completed"] is True, sequence)
    require(sequence["allowed_sequence"][4]["completed"] is True, sequence)
    require(sequence["allowed_sequence"][5]["blocking"] is True, sequence)
    sequence_artifact = sequence["artifacts"][0]
    require(sequence_artifact["artifact_type"] == artifact_name, sequence_artifact)
    require(
        sequence_artifact["current_stage"] == "release_gate_rerun_not_completed",
        sequence_artifact,
    )
    require(
        sequence_artifact["first_blocking_step"] == "rerun_release_gate_summary_offline",
        sequence_artifact,
    )
    require(
        sequence_artifact["allowed_next_stage"] == "release_gate_rerun_record_not_completed",
        sequence_artifact,
    )
    require(sequence_artifact["accepted"] is True, sequence_artifact)
    require(sequence_artifact["approved"] is True, sequence_artifact)
    require(sequence_artifact["persisted"] is True, sequence_artifact)

    approval = payload["receipt_artifact_evidence_package_transition_fourth_step_approval"]
    require(approval["current_stage"] == "release_gate_rerun_not_completed", approval)
    require(approval["prerequisite_acceptance_complete"] is True, approval)
    require(approval["acceptance_recorded"] is True, approval)
    require(approval["approval_ready"] is True, approval)
    require(approval["approval_recorded"] is True, approval)
    approval_artifact = approval["artifacts"][0]
    require(approval_artifact["artifact_type"] == artifact_name, approval_artifact)
    require(approval_artifact["accepted"] is True, approval_artifact)
    require(approval_artifact["approved"] is True, approval_artifact)
    require(approval_artifact["persisted"] is True, approval_artifact)
    require(approval_artifact["approval_ready"] is True, approval_artifact)

    persistence = payload["receipt_artifact_evidence_package_transition_fifth_step_persistence"]
    require(
        persistence["source_evidence_package_transition_fourth_step_approval_fingerprint"]
        == approval["evidence_package_transition_fourth_step_approval_fingerprint"],
        persistence,
    )
    require(
        persistence["current_stage"] == "release_gate_rerun_not_completed",
        persistence,
    )
    require(persistence["prerequisite_approval_complete"] is True, persistence)
    require(persistence["acceptance_recorded"] is True, persistence)
    require(persistence["approval_recorded"] is True, persistence)
    require(persistence["persistence_ready"] is True, persistence)
    require(persistence["package_persisted"] is True, persistence)
    require(persistence["present_persistence_item_count"] == 6, persistence)
    require(persistence["missing_persistence_item_count"] == 0, persistence)
    for item in persistence["persistence_items"]:
        require(item["present"] is True, item)
        require(item["blocking"] is False, item)
    persistence_artifact = persistence["artifacts"][0]
    require(persistence_artifact["artifact_type"] == artifact_name, persistence_artifact)
    require(persistence_artifact["accepted"] is True, persistence_artifact)
    require(persistence_artifact["approved"] is True, persistence_artifact)
    require(persistence_artifact["persisted"] is True, persistence_artifact)
    require(persistence_artifact["persistence_ready"] is True, persistence_artifact)

    rerun = payload["receipt_artifact_evidence_package_transition_sixth_step_release_gate_rerun"]
    require(
        rerun["source_evidence_package_transition_fifth_step_persistence_fingerprint"]
        == persistence["evidence_package_transition_fifth_step_persistence_fingerprint"],
        rerun,
    )
    require(rerun["current_stage"] == "release_gate_rerun_not_completed", rerun)
    require(rerun["approval_recorded"] is True, rerun)
    require(rerun["package_persisted"] is True, rerun)
    require(rerun["prerequisite_persistence_complete"] is True, rerun)
    require(rerun["present_release_gate_rerun_item_count"] == 2, rerun)
    rerun_artifact = rerun["artifacts"][0]
    require(rerun_artifact["artifact_type"] == artifact_name, rerun_artifact)
    require(rerun_artifact["accepted"] is True, rerun_artifact)
    require(rerun_artifact["approved"] is True, rerun_artifact)
    require(rerun_artifact["persisted"] is True, rerun_artifact)
    require(rerun_artifact["prerequisite_persistence_complete"] is True, rerun_artifact)

    record = payload[
        "receipt_artifact_evidence_package_transition_seventh_step_release_gate_rerun_record"
    ]
    require(
        record["source_evidence_package_transition_sixth_step_release_gate_rerun_fingerprint"]
        == rerun["evidence_package_transition_sixth_step_release_gate_rerun_fingerprint"],
        record,
    )
    require(record["current_stage"] == "release_gate_rerun_not_completed", record)
    require(record["approval_recorded"] is True, record)
    require(record["package_persisted"] is True, record)
    require(record["prerequisite_release_gate_rerun_complete"] is False, record)
    require(record["release_gate_rerun_record_ready"] is False, record)
    record_artifact = record["artifacts"][0]
    require(record_artifact["artifact_type"] == artifact_name, record_artifact)
    require(record_artifact["accepted"] is True, record_artifact)
    require(record_artifact["approved"] is True, record_artifact)
    require(record_artifact["persisted"] is True, record_artifact)

    readiness = payload["receipt_artifact_evidence_package_release_readiness"]
    require(
        readiness["source_evidence_package_transition_seventh_step_release_gate_rerun_record_fingerprint"]
        == record["evidence_package_transition_seventh_step_release_gate_rerun_record_fingerprint"],
        readiness,
    )
    require(readiness["current_stage"] == "release_gate_rerun_not_completed", readiness)
    require(readiness["approval_recorded"] is True, readiness)
    require(readiness["package_persisted"] is True, readiness)
    require(readiness["ready_release_readiness_artifact_count"] == 0, readiness)
    require(readiness["blocking_release_readiness_artifact_count"] == 1, readiness)
    readiness_artifact = readiness["artifacts"][0]
    require(readiness_artifact["artifact_type"] == artifact_name, readiness_artifact)
    require(readiness_artifact["accepted"] is True, readiness_artifact)
    require(readiness_artifact["approved"] is True, readiness_artifact)
    require(readiness_artifact["persisted"] is True, readiness_artifact)


def assert_locally_release_gate_rerun_completed_progression(
    payload: dict[str, object],
    artifact_name: str,
) -> None:
    require(payload["content_truth_validation_claimed"] is True, payload)
    require(payload["acceptance_recorded_claimed"] is True, payload)
    require(payload["approval_recorded_claimed"] is True, payload)
    require(payload["package_persisted_claimed"] is True, payload)
    require(payload["release_gate_rerun_completed_claimed"] is True, payload)
    require(payload["selected_artifact_content_truth_validated_locally"] is True, payload)
    require(payload["selected_artifact_acceptance_recorded_locally"] is True, payload)
    require(payload["selected_artifact_approval_recorded_locally"] is True, payload)
    require(payload["selected_artifact_package_persisted_locally"] is True, payload)
    require(
        payload["selected_artifact_release_gate_rerun_completed_locally"] is True,
        payload,
    )
    require(payload["accepted"] is True, payload)
    require(payload["approved"] is True, payload)
    require(payload["persisted"] is True, payload)
    require(payload["release_gate_rerun_completed"] is True, payload)

    status = payload["receipt_artifact_evidence_package_status"]
    require(
        status["current_package_status"]
        == "blocked_release_gate_rerun_record_not_completed",
        status,
    )
    require(
        status["next_blocking_stage"] == "release_gate_rerun_record_not_completed",
        status,
    )
    require(
        status["next_operator_step"]
        == "record_offline_release_gate_summary_rerun_result",
        status,
    )
    status_artifact = status["artifacts"][0]
    require(status_artifact["artifact_type"] == artifact_name, status_artifact)
    require(status_artifact["accepted"] is True, status_artifact)
    require(status_artifact["approved"] is True, status_artifact)
    require(status_artifact["persisted"] is True, status_artifact)
    require(status_artifact["release_gate_rerun_complete"] is True, status_artifact)
    require(
        status_artifact["next_blocking_stage"]
        == "release_gate_rerun_record_not_completed",
        status_artifact,
    )

    audit = payload["receipt_artifact_evidence_package_transition_audit"]
    require(
        audit["source_package_status"]
        == "blocked_release_gate_rerun_record_not_completed",
        audit,
    )
    require(audit["next_transition"] == "record_release_gate_summary_rerun_offline", audit)
    transition = audit["transitions"][0]
    require(transition["artifact_type"] == artifact_name, transition)
    require(transition["current_stage"] == "release_gate_rerun_completed", transition)
    require(
        transition["next_stage"] == "release_gate_rerun_record_not_completed",
        transition,
    )
    require(transition["accepted"] is True, transition)
    require(transition["approved"] is True, transition)
    require(transition["persisted"] is True, transition)
    require(transition["release_gate_rerun_complete"] is True, transition)
    require(transition["transition_completed"] is True, transition)

    sequence = payload["receipt_artifact_evidence_package_transition_sequence_guard"]
    require(
        sequence["first_blocking_step"] == "record_release_gate_summary_rerun_offline",
        sequence,
    )
    require(
        sequence["current_stage"] == "release_gate_rerun_record_not_completed",
        sequence,
    )
    require(
        sequence["allowed_next_stage"] == "release_gate_rerun_record_not_completed",
        sequence,
    )
    require(sequence["completed_step_count"] == 6, sequence)
    for index in range(6):
        require(sequence["allowed_sequence"][index]["completed"] is True, sequence)
    require(sequence["allowed_sequence"][6]["blocking"] is True, sequence)
    sequence_artifact = sequence["artifacts"][0]
    require(sequence_artifact["artifact_type"] == artifact_name, sequence_artifact)
    require(
        sequence_artifact["current_stage"] == "release_gate_rerun_record_not_completed",
        sequence_artifact,
    )
    require(
        sequence_artifact["first_blocking_step"]
        == "record_release_gate_summary_rerun_offline",
        sequence_artifact,
    )
    require(
        sequence_artifact["allowed_next_stage"]
        == "release_gate_rerun_record_not_completed",
        sequence_artifact,
    )
    require(sequence_artifact["accepted"] is True, sequence_artifact)
    require(sequence_artifact["approved"] is True, sequence_artifact)
    require(sequence_artifact["persisted"] is True, sequence_artifact)
    require(
        sequence_artifact["release_gate_rerun_complete"] is True,
        sequence_artifact,
    )

    rerun = payload["receipt_artifact_evidence_package_transition_sixth_step_release_gate_rerun"]
    require(
        rerun["current_stage"] == "release_gate_rerun_record_not_completed",
        rerun,
    )
    require(rerun["prerequisite_persistence_complete"] is True, rerun)
    require(rerun["approval_recorded"] is True, rerun)
    require(rerun["package_persisted"] is True, rerun)
    require(rerun["release_gate_rerun_ready"] is True, rerun)
    require(rerun["release_gate_rerun_complete"] is True, rerun)
    require(rerun["present_release_gate_rerun_item_count"] == 6, rerun)
    require(rerun["missing_release_gate_rerun_item_count"] == 0, rerun)
    for item in rerun["release_gate_rerun_items"]:
        require(item["present"] is True, item)
        require(item["blocking"] is False, item)
    rerun_artifact = rerun["artifacts"][0]
    require(rerun_artifact["artifact_type"] == artifact_name, rerun_artifact)
    require(rerun_artifact["accepted"] is True, rerun_artifact)
    require(rerun_artifact["approved"] is True, rerun_artifact)
    require(rerun_artifact["persisted"] is True, rerun_artifact)
    require(
        rerun_artifact["prerequisite_persistence_complete"] is True,
        rerun_artifact,
    )
    require(rerun_artifact["release_gate_rerun_ready"] is True, rerun_artifact)
    require(rerun_artifact["release_gate_rerun_complete"] is True, rerun_artifact)

    record = payload[
        "receipt_artifact_evidence_package_transition_seventh_step_release_gate_rerun_record"
    ]
    require(
        record["current_stage"] == "release_gate_rerun_record_not_completed",
        record,
    )
    require(record["prerequisite_release_gate_rerun_complete"] is True, record)
    require(record["release_gate_rerun_complete"] is True, record)
    require(record["release_gate_rerun_record_ready"] is False, record)
    require(record["release_gate_rerun_recorded"] is False, record)
    require(record["present_release_gate_rerun_record_item_count"] == 5, record)
    require(record["missing_release_gate_rerun_record_item_count"] == 1, record)
    require(record["release_gate_rerun_record_items"][0]["present"] is True, record)
    require(record["release_gate_rerun_record_items"][1]["present"] is False, record)
    require(record["release_gate_rerun_record_items"][1]["blocking"] is True, record)
    for item in record["release_gate_rerun_record_items"][2:]:
        require(item["present"] is True, item)
        require(item["blocking"] is False, item)
    record_artifact = record["artifacts"][0]
    require(record_artifact["artifact_type"] == artifact_name, record_artifact)
    require(record_artifact["accepted"] is True, record_artifact)
    require(record_artifact["approved"] is True, record_artifact)
    require(record_artifact["persisted"] is True, record_artifact)
    require(
        record_artifact["prerequisite_release_gate_rerun_complete"] is True,
        record_artifact,
    )
    require(
        record_artifact["release_gate_rerun_complete"] is True,
        record_artifact,
    )

    readiness = payload["receipt_artifact_evidence_package_release_readiness"]
    require(
        readiness["current_stage"] == "release_gate_rerun_record_not_completed",
        readiness,
    )
    require(readiness["package_persisted"] is True, readiness)
    require(readiness["release_gate_rerun_complete"] is True, readiness)
    require(readiness["release_gate_rerun_recorded"] is False, readiness)
    require(
        readiness["release_decision_reason"] == "release_gate_rerun_record_not_completed",
        readiness,
    )
    readiness_artifact = readiness["artifacts"][0]
    require(readiness_artifact["artifact_type"] == artifact_name, readiness_artifact)
    require(readiness_artifact["accepted"] is True, readiness_artifact)
    require(readiness_artifact["approved"] is True, readiness_artifact)
    require(readiness_artifact["persisted"] is True, readiness_artifact)
    require(
        readiness_artifact["release_gate_rerun_complete"] is True,
        readiness_artifact,
    )


def assert_locally_release_gate_rerun_recorded_progression(
    payload: dict[str, object],
    artifact_name: str,
) -> None:
    require(payload["content_truth_validation_claimed"] is True, payload)
    require(payload["acceptance_recorded_claimed"] is True, payload)
    require(payload["approval_recorded_claimed"] is True, payload)
    require(payload["package_persisted_claimed"] is True, payload)
    require(payload["release_gate_rerun_completed_claimed"] is True, payload)
    require(payload["release_gate_rerun_recorded_claimed"] is True, payload)
    require(payload["selected_artifact_content_truth_validated_locally"] is True, payload)
    require(payload["selected_artifact_acceptance_recorded_locally"] is True, payload)
    require(payload["selected_artifact_approval_recorded_locally"] is True, payload)
    require(payload["selected_artifact_package_persisted_locally"] is True, payload)
    require(
        payload["selected_artifact_release_gate_rerun_completed_locally"] is True,
        payload,
    )
    require(
        payload["selected_artifact_release_gate_rerun_recorded_locally"] is True,
        payload,
    )
    require(payload["accepted"] is True, payload)
    require(payload["approved"] is True, payload)
    require(payload["persisted"] is True, payload)
    require(payload["release_gate_rerun_completed"] is True, payload)
    require(payload["release_gate_rerun_recorded"] is True, payload)

    summary = payload["receipt_artifact_release_gate_summary"]
    require(summary["current_release_status"] == "ready_local_only", summary)
    require(
        summary["release_decision"] == "withhold_public_openai_serving_release",
        summary,
    )
    require(summary["release_decision_reason"] == "local_cli_non_authoritative", summary)
    require(summary["release_ready"] is True, summary)
    require(summary["release_allowed"] is False, summary)
    require(summary["artifact_ready_count"] == 1, summary)
    require(summary["artifact_release_blocking_count"] == 0, summary)
    summary_artifact = summary["artifacts"][0]
    require(summary_artifact["artifact_type"] == artifact_name, summary_artifact)
    require(summary_artifact["release_gate_rerun_recorded"] is True, summary_artifact)
    require(summary_artifact["release_blocking"] is False, summary_artifact)

    status = payload["receipt_artifact_evidence_package_status"]
    require(
        status["current_package_status"]
        == "ready_release_gate_rerun_record_completed",
        status,
    )
    require(status["next_blocking_stage"] == "none", status)
    require(status["next_operator_step"] == "none", status)
    require(status["package_ready"] is True, status)
    require(status["release_ready"] is True, status)
    require(status["release_allowed"] is False, status)
    status_artifact = status["artifacts"][0]
    require(status_artifact["artifact_type"] == artifact_name, status_artifact)
    require(status_artifact["release_gate_rerun_recorded"] is True, status_artifact)
    require(status_artifact["release_blocking"] is False, status_artifact)
    require(status_artifact["next_blocking_stage"] == "none", status_artifact)

    audit = payload["receipt_artifact_evidence_package_transition_audit"]
    require(audit["current_transition_state"] == "completed", audit)
    require(
        audit["source_package_status"] == "ready_release_gate_rerun_record_completed",
        audit,
    )
    require(audit["next_transition"] == "none", audit)
    require(audit["package_ready_after_transition"] is True, audit)
    require(audit["release_ready_after_transition"] is True, audit)
    transition = audit["transitions"][0]
    require(transition["artifact_type"] == artifact_name, transition)
    require(transition["current_stage"] == "release_gate_rerun_record_completed", transition)
    require(transition["next_stage"] == "none", transition)
    require(transition["release_gate_rerun_recorded"] is True, transition)
    require(transition["transition_completed"] is True, transition)
    require(transition["release_blocking"] is False, transition)

    sequence = payload["receipt_artifact_evidence_package_transition_sequence_guard"]
    require(sequence["current_sequence_state"] == "completed", sequence)
    require(sequence["first_blocking_step"] == "none", sequence)
    require(sequence["current_stage"] == "release_gate_rerun_record_completed", sequence)
    require(sequence["allowed_next_stage"] == "none", sequence)
    require(sequence["sequence_guard_passed"] is True, sequence)
    require(sequence["completed_step_count"] == 7, sequence)
    require(sequence["blocking_step_count"] == 0, sequence)
    for item in sequence["allowed_sequence"]:
        require(item["completed"] is True, item)
        require(item["blocking"] is False, item)
    sequence_artifact = sequence["artifacts"][0]
    require(sequence_artifact["artifact_type"] == artifact_name, sequence_artifact)
    require(
        sequence_artifact["current_stage"] == "release_gate_rerun_record_completed",
        sequence_artifact,
    )
    require(sequence_artifact["first_blocking_step"] == "none", sequence_artifact)
    require(sequence_artifact["allowed_next_stage"] == "none", sequence_artifact)
    require(sequence_artifact["sequence_guard_passed"] is True, sequence_artifact)
    require(sequence_artifact["release_gate_rerun_recorded"] is True, sequence_artifact)
    require(sequence_artifact["release_blocking"] is False, sequence_artifact)

    rerun = payload["receipt_artifact_evidence_package_transition_sixth_step_release_gate_rerun"]
    require(rerun["current_stage"] == "release_gate_rerun_record_completed", rerun)
    require(rerun["release_gate_rerun_ready"] is True, rerun)
    require(rerun["release_gate_rerun_complete"] is True, rerun)
    require(rerun["present_release_gate_rerun_item_count"] == 6, rerun)
    require(rerun["missing_release_gate_rerun_item_count"] == 0, rerun)
    for item in rerun["release_gate_rerun_items"]:
        require(item["present"] is True, item)
        require(item["blocking"] is False, item)
    rerun_artifact = rerun["artifacts"][0]
    require(rerun_artifact["artifact_type"] == artifact_name, rerun_artifact)
    require(rerun_artifact["release_gate_rerun_ready"] is True, rerun_artifact)
    require(rerun_artifact["release_gate_rerun_complete"] is True, rerun_artifact)
    require(rerun_artifact["release_gate_rerun_recorded"] is True, rerun_artifact)
    require(rerun_artifact["release_blocking"] is False, rerun_artifact)

    record = payload[
        "receipt_artifact_evidence_package_transition_seventh_step_release_gate_rerun_record"
    ]
    require(record["current_stage"] == "release_gate_rerun_record_completed", record)
    require(record["prerequisite_release_gate_rerun_complete"] is True, record)
    require(record["release_gate_rerun_complete"] is True, record)
    require(record["release_gate_rerun_record_ready"] is True, record)
    require(record["release_gate_rerun_recorded"] is True, record)
    require(record["present_release_gate_rerun_record_item_count"] == 6, record)
    require(record["missing_release_gate_rerun_record_item_count"] == 0, record)
    require(record["package_ready_after_release_gate_rerun_record"] is True, record)
    require(record["release_ready_after_release_gate_rerun_record"] is True, record)
    require(record["release_allowed_after_release_gate_rerun_record"] is False, record)
    for item in record["release_gate_rerun_record_items"]:
        require(item["present"] is True, item)
        require(item["blocking"] is False, item)
    record_artifact = record["artifacts"][0]
    require(record_artifact["artifact_type"] == artifact_name, record_artifact)
    require(record_artifact["release_gate_rerun_record_ready"] is True, record_artifact)
    require(record_artifact["release_gate_rerun_recorded"] is True, record_artifact)
    require(record_artifact["release_blocking"] is False, record_artifact)

    readiness = payload["receipt_artifact_evidence_package_release_readiness"]
    require(readiness["current_release_status"] == "ready_local_only", readiness)
    require(
        readiness["release_decision"] == "withhold_public_openai_serving_release",
        readiness,
    )
    require(readiness["release_decision_reason"] == "local_cli_non_authoritative", readiness)
    require(readiness["current_stage"] == "release_gate_rerun_record_completed", readiness)
    require(readiness["final_transition_step_complete"] is True, readiness)
    require(readiness["release_gate_rerun_recorded"] is True, readiness)
    require(readiness["ready_release_readiness_artifact_count"] == 1, readiness)
    require(readiness["blocking_release_readiness_artifact_count"] == 0, readiness)
    require(readiness["package_ready"] is True, readiness)
    require(readiness["release_ready"] is True, readiness)
    require(readiness["release_allowed"] is False, readiness)
    readiness_artifact = readiness["artifacts"][0]
    require(readiness_artifact["artifact_type"] == artifact_name, readiness_artifact)
    require(readiness_artifact["release_ready"] is True, readiness_artifact)
    require(readiness_artifact["final_transition_step_complete"] is True, readiness_artifact)
    require(readiness_artifact["release_gate_rerun_recorded"] is True, readiness_artifact)
    require(readiness_artifact["release_blocking"] is False, readiness_artifact)


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: public_200_receipt_artifact_smoke.py <cubulate>", file=sys.stderr)
        return 2

    cubulate = Path(sys.argv[1])
    valid_hash = "a" * 64

    code, scaffold = run_json([str(cubulate), "public-200-receipt-artifact", "--json"])
    require(code == 0, "scaffold command should pass")
    require(scaffold["schema"] == "local_agent_public_openai_200_receipt_artifact_local_boundary_v1", scaffold)
    require(scaffold["boundary"] == "local_cli_only", scaffold)
    require(scaffold["source_surface_version"] == "0.0.250", scaffold)
    require(scaffold["artifact_scaffold_ready"] is True, scaffold)
    require(scaffold["artifact_contract_ready"] is True, scaffold)
    require(scaffold["artifact_template_requested"] is False, scaffold)
    require(scaffold["artifact_template_ready"] is True, scaffold)
    require(scaffold["artifact_template_shape_only"] is True, scaffold)
    require(scaffold["artifact_template_authoritative_for_release"] is False, scaffold)
    require(scaffold["artifact_template_audit_requested"] is False, scaffold)
    require(scaffold["artifact_template_audit_ready"] is True, scaffold)
    require(scaffold["artifact_template_audit_shape_only"] is True, scaffold)
    require(scaffold["artifact_template_audit_authoritative_for_release"] is False, scaffold)
    require(scaffold["artifact_bundle_manifest_requested"] is False, scaffold)
    require(scaffold["artifact_bundle_manifest_preview_ready"] is True, scaffold)
    require(scaffold["artifact_bundle_manifest_shape_only"] is True, scaffold)
    require(scaffold["artifact_bundle_manifest_authoritative_for_release"] is False, scaffold)
    require(scaffold["local_validation_requested"] is False, scaffold)
    require(scaffold["local_validation_shape_only"] is True, scaffold)
    require(scaffold["local_validation_passed"] is False, scaffold)
    require(scaffold["artifact_content_file_supplied"] is False, scaffold)
    require(scaffold["artifact_content_file_path"] is None, scaffold)
    require(scaffold["artifact_content_file_readable"] is False, scaffold)
    require(scaffold["artifact_content_bytes_read"] == 0, scaffold)
    require(scaffold["artifact_content_sha256_computed"] is None, scaffold)
    require(scaffold["artifact_content_sha256_matches_receipt_hash"] is False, scaffold)
    require(scaffold["selected_artifact_content_present_locally"] is False, scaffold)
    require(scaffold["required_receipt_artifact_count"] == 5, scaffold)
    artifacts = scaffold["required_receipt_artifacts"]
    require(isinstance(artifacts, list) and len(artifacts) == 5, scaffold)
    artifact_names = {item["artifact_type"] for item in artifacts}
    require(artifact_names == REQUIRED_ARTIFACTS, artifact_names)
    for item in artifacts:
        require(item["hash_required"] is True, item)
        require(item["hash_algorithm"] == "sha256", item)
        require(item["content_truth_not_validated"] is True, item)
        require(item["local_shape_validation_only"] is True, item)
        require(item["accepted"] is False, item)
        require(item["approved"] is False, item)
        require(item["persisted"] is False, item)
        require("receipt_hash" in item["required_fields"], item)
    templates = scaffold["receipt_artifact_templates"]
    require(isinstance(templates, list) and len(templates) == 5, scaffold)
    require(scaffold["receipt_artifact_template_count"] == 5, scaffold)
    template_names = {item["artifact_type"] for item in templates}
    require(template_names == REQUIRED_ARTIFACTS, template_names)
    for item in templates:
        require(item["template_ready"] is True, item)
        require(item["template_authoritative_for_shape"] is True, item)
        require(item["local_cli_only"] is True, item)
        require(item["receipt_hash_algorithm"] == "sha256", item)
        require(item["receipt_hash_placeholder"] == "<64_hex_sha256>", item)
        require(item["shape_fingerprint_algorithm"] == "fnv1a64", item)
        require(item["shape_fingerprint"].startswith("fnv1a64:"), item)
        require(item["content_truth_not_validated"] is True, item)
        require(item["artifact_intake_enabled"] is False, item)
        require(item["accepted"] is False, item)
        require(item["approved"] is False, item)
        require(item["persisted"] is False, item)
        require(item["release_allowed"] is False, item)
        placeholders = item["field_placeholders"]
        require(isinstance(placeholders, dict), item)
        require(set(placeholders) == set(item["required_fields"]), item)
        require(placeholders["receipt_hash"] == "<receipt_hash>", item)
    audits = scaffold["receipt_artifact_template_audits"]
    require(isinstance(audits, list) and len(audits) == 5, scaffold)
    require(scaffold["receipt_artifact_template_audit_count"] == 5, scaffold)
    require(
        scaffold["receipt_artifact_template_audit_collection_fingerprint_algorithm"] == "fnv1a64",
        scaffold,
    )
    require(
        scaffold["receipt_artifact_template_audit_collection_fingerprint"].startswith("fnv1a64:"),
        scaffold,
    )
    audit_names = {item["artifact_type"] for item in audits}
    require(audit_names == REQUIRED_ARTIFACTS, audit_names)
    for item in audits:
        require(item["template_shape_audit_ready"] is True, item)
        require(item["shape_fingerprint_algorithm"] == "fnv1a64", item)
        require(item["shape_fingerprint"].startswith("fnv1a64:"), item)
        require(item["required_field_count"] == len(item["required_fields"]), item)
        require(item["receipt_hash_algorithm"] == "sha256", item)
        require(item["content_truth_not_validated"] is True, item)
        require(item["local_shape_audit_only"] is True, item)
        require(item["artifact_intake_enabled"] is False, item)
        require(item["accepted"] is False, item)
        require(item["approved"] is False, item)
        require(item["persisted"] is False, item)
        require(item["release_allowed"] is False, item)
        require("shape_only=true" in item["shape_material"], item)
    manifest = scaffold["receipt_artifact_bundle_manifest_preview"]
    require(manifest["manifest_preview_ready"] is True, manifest)
    require(manifest["boundary"] == "local_cli_only", manifest)
    require(
        manifest["bundle_manifest_schema"]
        == "local_agent_public_openai_200_receipt_artifact_bundle_manifest_preview_v1",
        manifest,
    )
    require(manifest["bundle_manifest_shape_only"] is True, manifest)
    require(manifest["bundle_manifest_authoritative_for_release"] is False, manifest)
    require(manifest["bundle_manifest_artifact_count"] == 5, manifest)
    require(manifest["bundle_manifest_fingerprint_algorithm"] == "fnv1a64", manifest)
    require(manifest["bundle_manifest_fingerprint"].startswith("fnv1a64:"), manifest)
    require("shape_only=true" in manifest["bundle_manifest_material"], manifest)
    require(scaffold["artifact_bundle_manifest_check_requested"] is False, scaffold)
    require(scaffold["artifact_bundle_manifest_check_ready"] is True, scaffold)
    require(scaffold["artifact_bundle_manifest_check_shape_only"] is True, scaffold)
    require(scaffold["artifact_bundle_manifest_check_authoritative_for_release"] is False, scaffold)
    require(scaffold["artifact_evidence_package_status_requested"] is False, scaffold)
    require(scaffold["artifact_evidence_package_status_ready"] is True, scaffold)
    require(scaffold["artifact_evidence_package_status_shape_only"] is True, scaffold)
    require(scaffold["artifact_evidence_package_status_authoritative_for_release"] is False, scaffold)
    require(scaffold["artifact_evidence_package_status_check_requested"] is False, scaffold)
    require(scaffold["artifact_evidence_package_status_check_ready"] is True, scaffold)
    require(scaffold["artifact_evidence_package_status_check_shape_only"] is True, scaffold)
    require(scaffold["artifact_evidence_package_status_check_authoritative_for_release"] is False, scaffold)
    require(scaffold["artifact_evidence_package_transition_audit_requested"] is False, scaffold)
    require(scaffold["artifact_evidence_package_transition_audit_ready"] is True, scaffold)
    require(scaffold["artifact_evidence_package_transition_audit_shape_only"] is True, scaffold)
    require(
        scaffold["artifact_evidence_package_transition_audit_authoritative_for_release"] is False,
        scaffold,
    )
    require(scaffold["artifact_evidence_package_transition_audit_check_requested"] is False, scaffold)
    require(scaffold["artifact_evidence_package_transition_audit_check_ready"] is True, scaffold)
    require(scaffold["artifact_evidence_package_transition_audit_check_shape_only"] is True, scaffold)
    require(
        scaffold["artifact_evidence_package_transition_audit_check_authoritative_for_release"]
        is False,
        scaffold,
    )
    require(scaffold["evidence_package_transition_audit_fingerprint_supplied"] is False, scaffold)
    require(scaffold["evidence_package_transition_audit_fingerprint_input"] is None, scaffold)
    require(scaffold["artifact_evidence_package_transition_sequence_guard_requested"] is False, scaffold)
    require(scaffold["artifact_evidence_package_transition_sequence_guard_ready"] is True, scaffold)
    require(scaffold["artifact_evidence_package_transition_sequence_guard_shape_only"] is True, scaffold)
    require(
        scaffold["artifact_evidence_package_transition_sequence_guard_authoritative_for_release"]
        is False,
        scaffold,
    )
    require(scaffold["artifact_evidence_package_transition_sequence_guard_check_requested"] is False, scaffold)
    require(scaffold["artifact_evidence_package_transition_sequence_guard_check_ready"] is True, scaffold)
    require(scaffold["artifact_evidence_package_transition_sequence_guard_check_shape_only"] is True, scaffold)
    require(
        scaffold[
            "artifact_evidence_package_transition_sequence_guard_check_authoritative_for_release"
        ]
        is False,
        scaffold,
    )
    require(scaffold["evidence_package_transition_sequence_guard_fingerprint_supplied"] is False, scaffold)
    require(scaffold["evidence_package_transition_sequence_guard_fingerprint_input"] is None, scaffold)
    require(scaffold["artifact_evidence_package_transition_first_step_handoff_requested"] is False, scaffold)
    require(scaffold["artifact_evidence_package_transition_first_step_handoff_ready"] is True, scaffold)
    require(scaffold["artifact_evidence_package_transition_first_step_handoff_shape_only"] is True, scaffold)
    require(
        scaffold["artifact_evidence_package_transition_first_step_handoff_authoritative_for_release"]
        is False,
        scaffold,
    )
    require(
        scaffold["artifact_evidence_package_transition_first_step_handoff_check_requested"] is False,
        scaffold,
    )
    require(scaffold["artifact_evidence_package_transition_first_step_handoff_check_ready"] is True, scaffold)
    require(
        scaffold["artifact_evidence_package_transition_first_step_handoff_check_shape_only"] is True,
        scaffold,
    )
    require(
        scaffold[
            "artifact_evidence_package_transition_first_step_handoff_check_authoritative_for_release"
        ]
        is False,
        scaffold,
    )
    require(
        scaffold["evidence_package_transition_first_step_handoff_fingerprint_supplied"] is False,
        scaffold,
    )
    require(scaffold["evidence_package_transition_first_step_handoff_fingerprint_input"] is None, scaffold)
    require(
        scaffold["artifact_evidence_package_transition_second_step_truth_validation_requested"]
        is False,
        scaffold,
    )
    require(
        scaffold["artifact_evidence_package_transition_second_step_truth_validation_ready"] is True,
        scaffold,
    )
    require(
        scaffold["artifact_evidence_package_transition_second_step_truth_validation_shape_only"]
        is True,
        scaffold,
    )
    require(
        scaffold[
            "artifact_evidence_package_transition_second_step_truth_validation_authoritative_for_release"
        ]
        is False,
        scaffold,
    )
    require(
        scaffold[
            "artifact_evidence_package_transition_second_step_truth_validation_check_requested"
        ]
        is False,
        scaffold,
    )
    require(
        scaffold["artifact_evidence_package_transition_second_step_truth_validation_check_ready"]
        is True,
        scaffold,
    )
    require(
        scaffold[
            "artifact_evidence_package_transition_second_step_truth_validation_check_shape_only"
        ]
        is True,
        scaffold,
    )
    require(
        scaffold[
            "artifact_evidence_package_transition_second_step_truth_validation_check_authoritative_for_release"
        ]
        is False,
        scaffold,
    )
    require(
        scaffold[
            "evidence_package_transition_second_step_truth_validation_fingerprint_supplied"
        ]
        is False,
        scaffold,
    )
    require(
        scaffold[
            "evidence_package_transition_second_step_truth_validation_fingerprint_input"
        ]
        is None,
        scaffold,
    )
    require(
        scaffold["artifact_evidence_package_transition_third_step_acceptance_requested"]
        is False,
        scaffold,
    )
    require(
        scaffold["artifact_evidence_package_transition_third_step_acceptance_ready"] is True,
        scaffold,
    )
    require(
        scaffold["artifact_evidence_package_transition_third_step_acceptance_shape_only"]
        is True,
        scaffold,
    )
    require(
        scaffold[
            "artifact_evidence_package_transition_third_step_acceptance_authoritative_for_release"
        ]
        is False,
        scaffold,
    )
    require(
        scaffold[
            "artifact_evidence_package_transition_third_step_acceptance_check_requested"
        ]
        is False,
        scaffold,
    )
    require(
        scaffold["artifact_evidence_package_transition_third_step_acceptance_check_ready"]
        is True,
        scaffold,
    )
    require(
        scaffold[
            "artifact_evidence_package_transition_third_step_acceptance_check_shape_only"
        ]
        is True,
        scaffold,
    )
    require(
        scaffold[
            "artifact_evidence_package_transition_third_step_acceptance_check_authoritative_for_release"
        ]
        is False,
        scaffold,
    )
    require(
        scaffold["evidence_package_transition_third_step_acceptance_fingerprint_supplied"]
        is False,
        scaffold,
    )
    require(
        scaffold["evidence_package_transition_third_step_acceptance_fingerprint_input"]
        is None,
        scaffold,
    )
    require(
        scaffold["artifact_evidence_package_transition_fourth_step_approval_requested"]
        is False,
        scaffold,
    )
    require(
        scaffold["artifact_evidence_package_transition_fourth_step_approval_ready"] is True,
        scaffold,
    )
    require(
        scaffold["artifact_evidence_package_transition_fourth_step_approval_shape_only"]
        is True,
        scaffold,
    )
    require(
        scaffold[
            "artifact_evidence_package_transition_fourth_step_approval_authoritative_for_release"
        ]
        is False,
        scaffold,
    )
    require(
        scaffold[
            "artifact_evidence_package_transition_fourth_step_approval_check_requested"
        ]
        is False,
        scaffold,
    )
    require(
        scaffold["artifact_evidence_package_transition_fourth_step_approval_check_ready"]
        is True,
        scaffold,
    )
    require(
        scaffold[
            "artifact_evidence_package_transition_fourth_step_approval_check_shape_only"
        ]
        is True,
        scaffold,
    )
    require(
        scaffold[
            "artifact_evidence_package_transition_fourth_step_approval_check_authoritative_for_release"
        ]
        is False,
        scaffold,
    )
    require(
        scaffold["evidence_package_transition_fourth_step_approval_fingerprint_supplied"]
        is False,
        scaffold,
    )
    require(
        scaffold["evidence_package_transition_fourth_step_approval_fingerprint_input"]
        is None,
        scaffold,
    )
    require(
        scaffold["artifact_evidence_package_transition_fifth_step_persistence_requested"]
        is False,
        scaffold,
    )
    require(
        scaffold["artifact_evidence_package_transition_fifth_step_persistence_ready"] is True,
        scaffold,
    )
    require(
        scaffold["artifact_evidence_package_transition_fifth_step_persistence_shape_only"]
        is True,
        scaffold,
    )
    require(
        scaffold[
            "artifact_evidence_package_transition_fifth_step_persistence_authoritative_for_release"
        ]
        is False,
        scaffold,
    )
    require(
        scaffold[
            "artifact_evidence_package_transition_fifth_step_persistence_check_requested"
        ]
        is False,
        scaffold,
    )
    require(
        scaffold["artifact_evidence_package_transition_fifth_step_persistence_check_ready"]
        is True,
        scaffold,
    )
    require(
        scaffold[
            "artifact_evidence_package_transition_fifth_step_persistence_check_shape_only"
        ]
        is True,
        scaffold,
    )
    require(
        scaffold[
            "artifact_evidence_package_transition_fifth_step_persistence_check_authoritative_for_release"
        ]
        is False,
        scaffold,
    )
    require(
        scaffold["evidence_package_transition_fifth_step_persistence_fingerprint_supplied"]
        is False,
        scaffold,
    )
    require(
        scaffold["evidence_package_transition_fifth_step_persistence_fingerprint_input"]
        is None,
        scaffold,
    )
    require(
        scaffold["artifact_evidence_package_transition_sixth_step_release_gate_rerun_requested"]
        is False,
        scaffold,
    )
    require(
        scaffold["artifact_evidence_package_transition_sixth_step_release_gate_rerun_ready"]
        is True,
        scaffold,
    )
    require(
        scaffold["artifact_evidence_package_transition_sixth_step_release_gate_rerun_shape_only"]
        is True,
        scaffold,
    )
    require(
        scaffold[
            "artifact_evidence_package_transition_sixth_step_release_gate_rerun_authoritative_for_release"
        ]
        is False,
        scaffold,
    )
    require(
        scaffold[
            "artifact_evidence_package_transition_sixth_step_release_gate_rerun_check_requested"
        ]
        is False,
        scaffold,
    )
    require(
        scaffold[
            "artifact_evidence_package_transition_sixth_step_release_gate_rerun_check_ready"
        ]
        is True,
        scaffold,
    )
    require(
        scaffold[
            "artifact_evidence_package_transition_sixth_step_release_gate_rerun_check_shape_only"
        ]
        is True,
        scaffold,
    )
    require(
        scaffold[
            "artifact_evidence_package_transition_sixth_step_release_gate_rerun_check_authoritative_for_release"
        ]
        is False,
        scaffold,
    )
    require(
        scaffold[
            "evidence_package_transition_sixth_step_release_gate_rerun_fingerprint_supplied"
        ]
        is False,
        scaffold,
    )
    require(
        scaffold[
            "evidence_package_transition_sixth_step_release_gate_rerun_fingerprint_input"
        ]
        is None,
        scaffold,
    )
    require(
        scaffold[
            "artifact_evidence_package_transition_seventh_step_release_gate_rerun_record_requested"
        ]
        is False,
        scaffold,
    )
    require(
        scaffold[
            "artifact_evidence_package_transition_seventh_step_release_gate_rerun_record_ready"
        ]
        is True,
        scaffold,
    )
    require(
        scaffold[
            "artifact_evidence_package_transition_seventh_step_release_gate_rerun_record_shape_only"
        ]
        is True,
        scaffold,
    )
    require(
        scaffold[
            "artifact_evidence_package_transition_seventh_step_release_gate_rerun_record_authoritative_for_release"
        ]
        is False,
        scaffold,
    )
    require(
        scaffold[
            "artifact_evidence_package_transition_seventh_step_release_gate_rerun_record_check_requested"
        ]
        is False,
        scaffold,
    )
    require(
        scaffold[
            "artifact_evidence_package_transition_seventh_step_release_gate_rerun_record_check_ready"
        ]
        is True,
        scaffold,
    )
    require(
        scaffold[
            "artifact_evidence_package_transition_seventh_step_release_gate_rerun_record_check_shape_only"
        ]
        is True,
        scaffold,
    )
    require(
        scaffold[
            "artifact_evidence_package_transition_seventh_step_release_gate_rerun_record_check_authoritative_for_release"
        ]
        is False,
        scaffold,
    )
    require(
        scaffold[
            "evidence_package_transition_seventh_step_release_gate_rerun_record_fingerprint_supplied"
        ]
        is False,
        scaffold,
    )
    require(
        scaffold[
            "evidence_package_transition_seventh_step_release_gate_rerun_record_fingerprint_input"
        ]
        is None,
        scaffold,
    )
    require(scaffold["artifact_evidence_package_release_readiness_requested"] is False, scaffold)
    require(scaffold["artifact_evidence_package_release_readiness_ready"] is True, scaffold)
    require(
        scaffold["artifact_evidence_package_release_readiness_shape_only"] is True,
        scaffold,
    )
    require(
        scaffold["artifact_evidence_package_release_readiness_authoritative_for_release"]
        is False,
        scaffold,
    )
    require(
        scaffold["artifact_evidence_package_release_readiness_check_requested"] is False,
        scaffold,
    )
    require(
        scaffold["artifact_evidence_package_release_readiness_check_ready"] is True,
        scaffold,
    )
    require(
        scaffold["artifact_evidence_package_release_readiness_check_shape_only"] is True,
        scaffold,
    )
    require(
        scaffold["artifact_evidence_package_release_readiness_check_authoritative_for_release"]
        is False,
        scaffold,
    )
    require(scaffold["evidence_package_release_readiness_fingerprint_supplied"] is False, scaffold)
    require(scaffold["evidence_package_release_readiness_fingerprint_input"] is None, scaffold)
    require(scaffold["evidence_package_status_fingerprint_supplied"] is False, scaffold)
    require(scaffold["evidence_package_status_fingerprint_input"] is None, scaffold)
    require(scaffold["bundle_manifest_fingerprint_supplied"] is False, scaffold)
    require(scaffold["bundle_manifest_fingerprint_input"] is None, scaffold)
    require(scaffold["bundle_manifest_fingerprint_computed"] == manifest["bundle_manifest_fingerprint"], scaffold)
    require(scaffold["bundle_manifest_consistency_check_passed"] is False, scaffold)
    require(scaffold["artifact_readiness_checklist_check_requested"] is False, scaffold)
    require(scaffold["artifact_readiness_checklist_check_ready"] is True, scaffold)
    require(scaffold["artifact_readiness_checklist_check_shape_only"] is True, scaffold)
    require(scaffold["artifact_readiness_checklist_check_authoritative_for_release"] is False, scaffold)
    require(scaffold["readiness_checklist_fingerprint_supplied"] is False, scaffold)
    require(scaffold["readiness_checklist_fingerprint_input"] is None, scaffold)
    assert_readiness_checklist(scaffold, 5, REQUIRED_ARTIFACTS, requested=False)
    assert_release_gate_summary(scaffold, 5, REQUIRED_ARTIFACTS, requested=False)
    assert_evidence_package_status(scaffold, 5, REQUIRED_ARTIFACTS, requested=False)
    assert_evidence_package_transition_audit(scaffold, 5, REQUIRED_ARTIFACTS, requested=False)
    assert_evidence_package_transition_sequence_guard(
        scaffold,
        5,
        REQUIRED_ARTIFACTS,
        requested=False,
    )
    assert_evidence_package_transition_first_step_handoff(
        scaffold,
        5,
        REQUIRED_ARTIFACTS,
        requested=False,
    )
    assert_evidence_package_transition_second_step_truth_validation(
        scaffold,
        5,
        REQUIRED_ARTIFACTS,
        requested=False,
    )
    assert_evidence_package_transition_third_step_acceptance(
        scaffold,
        5,
        REQUIRED_ARTIFACTS,
        requested=False,
    )
    assert_evidence_package_transition_fourth_step_approval(
        scaffold,
        5,
        REQUIRED_ARTIFACTS,
        requested=False,
    )
    assert_evidence_package_transition_fifth_step_persistence(
        scaffold,
        5,
        REQUIRED_ARTIFACTS,
        requested=False,
    )
    assert_evidence_package_transition_sixth_step_release_gate_rerun(
        scaffold,
        5,
        REQUIRED_ARTIFACTS,
        requested=False,
    )
    assert_evidence_package_transition_seventh_step_release_gate_rerun_record(
        scaffold,
        5,
        REQUIRED_ARTIFACTS,
        requested=False,
    )
    assert_evidence_package_release_readiness(
        scaffold,
        5,
        REQUIRED_ARTIFACTS,
        requested=False,
    )
    require(
        scaffold["evidence_package_transition_audit_fingerprint_computed"]
        == scaffold["receipt_artifact_evidence_package_transition_audit"][
            "evidence_package_transition_audit_fingerprint"
        ],
        scaffold,
    )
    require(scaffold["evidence_package_transition_audit_consistency_check_passed"] is False, scaffold)
    require(
        scaffold["evidence_package_transition_sequence_guard_fingerprint_computed"]
        == scaffold["receipt_artifact_evidence_package_transition_sequence_guard"][
            "evidence_package_transition_sequence_guard_fingerprint"
        ],
        scaffold,
    )
    require(
        scaffold["evidence_package_transition_sequence_guard_consistency_check_passed"] is False,
        scaffold,
    )
    require(
        scaffold["evidence_package_transition_first_step_handoff_fingerprint_computed"]
        == scaffold["receipt_artifact_evidence_package_transition_first_step_handoff"][
            "evidence_package_transition_first_step_handoff_fingerprint"
        ],
        scaffold,
    )
    require(
        scaffold["evidence_package_transition_first_step_handoff_consistency_check_passed"] is False,
        scaffold,
    )
    require(
        scaffold["evidence_package_transition_second_step_truth_validation_fingerprint_computed"]
        == scaffold[
            "receipt_artifact_evidence_package_transition_second_step_truth_validation"
        ]["evidence_package_transition_second_step_truth_validation_fingerprint"],
        scaffold,
    )
    require(
        scaffold[
            "evidence_package_transition_second_step_truth_validation_consistency_check_passed"
        ]
        is False,
        scaffold,
    )
    require(
        scaffold["evidence_package_transition_third_step_acceptance_fingerprint_computed"]
        == scaffold["receipt_artifact_evidence_package_transition_third_step_acceptance"][
            "evidence_package_transition_third_step_acceptance_fingerprint"
        ],
        scaffold,
    )
    require(
        scaffold["evidence_package_transition_third_step_acceptance_consistency_check_passed"]
        is False,
        scaffold,
    )
    require(
        scaffold["evidence_package_transition_fourth_step_approval_fingerprint_computed"]
        == scaffold["receipt_artifact_evidence_package_transition_fourth_step_approval"][
            "evidence_package_transition_fourth_step_approval_fingerprint"
        ],
        scaffold,
    )
    require(
        scaffold["evidence_package_transition_fourth_step_approval_consistency_check_passed"]
        is False,
        scaffold,
    )
    require(
        scaffold["evidence_package_transition_fifth_step_persistence_fingerprint_computed"]
        == scaffold["receipt_artifact_evidence_package_transition_fifth_step_persistence"][
            "evidence_package_transition_fifth_step_persistence_fingerprint"
        ],
        scaffold,
    )
    require(
        scaffold["evidence_package_transition_fifth_step_persistence_consistency_check_passed"]
        is False,
        scaffold,
    )
    require(
        scaffold[
            "evidence_package_transition_sixth_step_release_gate_rerun_fingerprint_computed"
        ]
        == scaffold[
            "receipt_artifact_evidence_package_transition_sixth_step_release_gate_rerun"
        ]["evidence_package_transition_sixth_step_release_gate_rerun_fingerprint"],
        scaffold,
    )
    require(
        scaffold[
            "evidence_package_transition_sixth_step_release_gate_rerun_consistency_check_passed"
        ]
        is False,
        scaffold,
    )
    require(
        scaffold[
            "evidence_package_transition_seventh_step_release_gate_rerun_record_fingerprint_computed"
        ]
        == scaffold[
            "receipt_artifact_evidence_package_transition_seventh_step_release_gate_rerun_record"
        ]["evidence_package_transition_seventh_step_release_gate_rerun_record_fingerprint"],
        scaffold,
    )
    require(
        scaffold[
            "evidence_package_transition_seventh_step_release_gate_rerun_record_consistency_check_passed"
        ]
        is False,
        scaffold,
    )
    require(
        scaffold["evidence_package_release_readiness_fingerprint_computed"]
        == scaffold["receipt_artifact_evidence_package_release_readiness"][
            "evidence_package_release_readiness_fingerprint"
        ],
        scaffold,
    )
    require(
        scaffold["evidence_package_release_readiness_consistency_check_passed"] is False,
        scaffold,
    )
    require(
        scaffold["evidence_package_status_fingerprint_computed"]
        == scaffold["receipt_artifact_evidence_package_status"]["evidence_package_status_fingerprint"],
        scaffold,
    )
    require(scaffold["evidence_package_status_consistency_check_passed"] is False, scaffold)
    require(scaffold["artifact_release_gate_summary_check_requested"] is False, scaffold)
    require(scaffold["artifact_release_gate_summary_check_ready"] is True, scaffold)
    require(scaffold["artifact_release_gate_summary_check_shape_only"] is True, scaffold)
    require(scaffold["artifact_release_gate_summary_check_authoritative_for_release"] is False, scaffold)
    require(scaffold["release_gate_summary_fingerprint_supplied"] is False, scaffold)
    require(scaffold["release_gate_summary_fingerprint_input"] is None, scaffold)
    require(
        scaffold["readiness_checklist_fingerprint_computed"]
        == scaffold["receipt_artifact_readiness_checklist"]["readiness_checklist_fingerprint"],
        scaffold,
    )
    require(scaffold["readiness_checklist_consistency_check_passed"] is False, scaffold)
    require(
        scaffold["release_gate_summary_fingerprint_computed"]
        == scaffold["receipt_artifact_release_gate_summary"]["release_gate_summary_fingerprint"],
        scaffold,
    )
    require(scaffold["release_gate_summary_consistency_check_passed"] is False, scaffold)
    require(manifest["source_template_audit_collection_fingerprint_algorithm"] == "fnv1a64", manifest)
    require(manifest["source_template_audit_collection_fingerprint"].startswith("fnv1a64:"), manifest)
    manifest_artifacts = manifest["artifacts"]
    require(isinstance(manifest_artifacts, list) and len(manifest_artifacts) == 5, manifest)
    require({item["artifact_type"] for item in manifest_artifacts} == REQUIRED_ARTIFACTS, manifest)
    for item in manifest_artifacts:
        require(item["shape_fingerprint_algorithm"] == "fnv1a64", item)
        require(item["shape_fingerprint"].startswith("fnv1a64:"), item)
        require(item["receipt_hash_algorithm"] == "sha256", item)
        require(item["content_truth_not_validated"] is True, item)
        require(item["artifact_intake_enabled"] is False, item)
        require(item["accepted"] is False, item)
        require(item["approved"] is False, item)
        require(item["persisted"] is False, item)
        require(item["release_allowed"] is False, item)
    for field in [
        "artifact_intake_enabled",
        "artifact_storage_enabled",
        "artifact_validation_enabled",
        "artifact_acceptance_enabled",
        "artifact_approval_enabled",
        "artifact_persistence_enabled",
        "receipt_intake_enabled",
        "accepted",
        "approved",
        "persisted",
        "release_allowed",
    ]:
        require(manifest[field] is False, f"manifest {field} should remain false")
    assert_closed_public_state(scaffold)

    code, single_template = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "public_redaction_audit_report",
        "--template",
        "--json",
    ])
    require(code == 0, "known artifact template should pass")
    require(single_template["artifact_template_requested"] is True, single_template)
    require(single_template["receipt_artifact_template_count"] == 1, single_template)
    require(single_template["receipt_artifact_template_audit_count"] == 1, single_template)
    template = single_template["receipt_artifact_templates"][0]
    require(template["artifact_type"] == "public_redaction_audit_report", template)
    require(template["field_placeholders"]["request_echo_absent"] == "<request_echo_absent>", template)
    assert_closed_public_state(single_template)

    code, single_audit = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "operator_approval_record",
        "--template-audit",
        "--json",
    ])
    require(code == 0, "known artifact template audit should pass")
    require(single_audit["artifact_template_audit_requested"] is True, single_audit)
    require(single_audit["receipt_artifact_template_audit_count"] == 1, single_audit)
    audit = single_audit["receipt_artifact_template_audits"][0]
    require(audit["artifact_type"] == "operator_approval_record", audit)
    require(audit["shape_fingerprint"].startswith("fnv1a64:"), audit)
    require("approved_release_gate" in audit["shape_material"], audit)
    assert_closed_public_state(single_audit)

    code, single_manifest = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "manual_operator_command_record",
        "--bundle-manifest",
        "--json",
    ])
    require(code == 0, "known artifact bundle manifest preview should pass")
    require(single_manifest["artifact_bundle_manifest_requested"] is True, single_manifest)
    manifest = single_manifest["receipt_artifact_bundle_manifest_preview"]
    require(manifest["bundle_manifest_artifact_count"] == 1, manifest)
    require(manifest["bundle_manifest_fingerprint"].startswith("fnv1a64:"), manifest)
    require(manifest["artifacts"][0]["artifact_type"] == "manual_operator_command_record", manifest)
    require(manifest["release_allowed"] is False, manifest)
    assert_closed_public_state(single_manifest)
    single_manifest_fingerprint = manifest["bundle_manifest_fingerprint"]

    code, evidence_status = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--evidence-package-status",
        "--json",
    ])
    require(code == 0, "evidence package status for all artifacts should pass")
    assert_evidence_package_status(evidence_status, 5, REQUIRED_ARTIFACTS, requested=True)
    assert_closed_public_state(evidence_status)
    all_evidence_package_status_fingerprint = evidence_status[
        "receipt_artifact_evidence_package_status"
    ]["evidence_package_status_fingerprint"]

    code, single_evidence_status = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "public_route_behavior_test_report",
        "--evidence-package-status",
        "--json",
    ])
    require(code == 0, "evidence package status for known artifact should pass")
    assert_evidence_package_status(
        single_evidence_status,
        1,
        {"public_route_behavior_test_report"},
        requested=True,
    )
    assert_closed_public_state(single_evidence_status)
    single_evidence_package_status_fingerprint = single_evidence_status[
        "receipt_artifact_evidence_package_status"
    ]["evidence_package_status_fingerprint"]

    code, evidence_status_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--evidence-package-status-check",
        "--evidence-package-status-fingerprint",
        all_evidence_package_status_fingerprint,
        "--json",
    ])
    require(code == 0, "evidence package status consistency check should pass")
    require(
        evidence_status_check["artifact_evidence_package_status_check_requested"] is True,
        evidence_status_check,
    )
    require(
        evidence_status_check["evidence_package_status_fingerprint_supplied"] is True,
        evidence_status_check,
    )
    require(
        evidence_status_check["evidence_package_status_fingerprint_input"]
        == all_evidence_package_status_fingerprint,
        evidence_status_check,
    )
    require(
        evidence_status_check["evidence_package_status_fingerprint_computed"]
        == all_evidence_package_status_fingerprint,
        evidence_status_check,
    )
    require(
        evidence_status_check["evidence_package_status_consistency_check_passed"] is True,
        evidence_status_check,
    )
    assert_evidence_package_status(
        evidence_status_check,
        5,
        REQUIRED_ARTIFACTS,
        requested=False,
    )
    assert_evidence_package_transition_audit(
        evidence_status_check,
        5,
        REQUIRED_ARTIFACTS,
        requested=False,
    )
    assert_evidence_package_transition_sequence_guard(
        evidence_status_check,
        5,
        REQUIRED_ARTIFACTS,
        requested=False,
    )
    assert_closed_public_state(evidence_status_check)

    code, transition_audit = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--evidence-package-transition-audit",
        "--json",
    ])
    require(code == 0, "evidence package transition audit for all artifacts should pass")
    assert_evidence_package_transition_audit(
        transition_audit,
        5,
        REQUIRED_ARTIFACTS,
        requested=True,
    )
    assert_closed_public_state(transition_audit)
    all_transition_audit_fingerprint = transition_audit[
        "receipt_artifact_evidence_package_transition_audit"
    ]["evidence_package_transition_audit_fingerprint"]

    code, single_transition_audit = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "public_redaction_audit_report",
        "--evidence-package-transition-audit",
        "--json",
    ])
    require(code == 0, "single evidence package transition audit should pass")
    assert_evidence_package_transition_audit(
        single_transition_audit,
        1,
        {"public_redaction_audit_report"},
        requested=True,
    )
    assert_closed_public_state(single_transition_audit)
    single_transition_audit_fingerprint = single_transition_audit[
        "receipt_artifact_evidence_package_transition_audit"
    ]["evidence_package_transition_audit_fingerprint"]

    code, transition_audit_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--evidence-package-transition-audit-check",
        "--evidence-package-transition-audit-fingerprint",
        all_transition_audit_fingerprint,
        "--json",
    ])
    require(code == 0, "evidence package transition audit consistency check should pass")
    require(
        transition_audit_check["artifact_evidence_package_transition_audit_check_requested"]
        is True,
        transition_audit_check,
    )
    require(
        transition_audit_check["evidence_package_transition_audit_fingerprint_supplied"]
        is True,
        transition_audit_check,
    )
    require(
        transition_audit_check["evidence_package_transition_audit_fingerprint_input"]
        == all_transition_audit_fingerprint,
        transition_audit_check,
    )
    require(
        transition_audit_check["evidence_package_transition_audit_fingerprint_computed"]
        == all_transition_audit_fingerprint,
        transition_audit_check,
    )
    require(
        transition_audit_check["evidence_package_transition_audit_consistency_check_passed"]
        is True,
        transition_audit_check,
    )
    assert_evidence_package_transition_audit(
        transition_audit_check,
        5,
        REQUIRED_ARTIFACTS,
        requested=False,
    )
    assert_evidence_package_transition_sequence_guard(
        transition_audit_check,
        5,
        REQUIRED_ARTIFACTS,
        requested=False,
    )
    assert_closed_public_state(transition_audit_check)

    code, transition_sequence_guard = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--evidence-package-transition-sequence-guard",
        "--json",
    ])
    require(code == 0, "evidence package transition sequence guard for all artifacts should pass")
    assert_evidence_package_transition_sequence_guard(
        transition_sequence_guard,
        5,
        REQUIRED_ARTIFACTS,
        requested=True,
    )
    assert_closed_public_state(transition_sequence_guard)
    all_transition_sequence_guard_fingerprint = transition_sequence_guard[
        "receipt_artifact_evidence_package_transition_sequence_guard"
    ]["evidence_package_transition_sequence_guard_fingerprint"]

    code, single_transition_sequence_guard = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "operator_approval_record",
        "--evidence-package-transition-sequence-guard",
        "--json",
    ])
    require(code == 0, "single evidence package transition sequence guard should pass")
    assert_evidence_package_transition_sequence_guard(
        single_transition_sequence_guard,
        1,
        {"operator_approval_record"},
        requested=True,
    )
    assert_closed_public_state(single_transition_sequence_guard)
    single_transition_sequence_guard_fingerprint = single_transition_sequence_guard[
        "receipt_artifact_evidence_package_transition_sequence_guard"
    ]["evidence_package_transition_sequence_guard_fingerprint"]

    code, transition_sequence_guard_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--evidence-package-transition-sequence-guard-check",
        "--evidence-package-transition-sequence-guard-fingerprint",
        all_transition_sequence_guard_fingerprint,
        "--json",
    ])
    require(code == 0, "evidence package transition sequence guard check should pass")
    require(
        transition_sequence_guard_check[
            "artifact_evidence_package_transition_sequence_guard_check_requested"
        ]
        is True,
        transition_sequence_guard_check,
    )
    require(
        transition_sequence_guard_check[
            "evidence_package_transition_sequence_guard_fingerprint_supplied"
        ]
        is True,
        transition_sequence_guard_check,
    )
    require(
        transition_sequence_guard_check[
            "evidence_package_transition_sequence_guard_fingerprint_input"
        ]
        == all_transition_sequence_guard_fingerprint,
        transition_sequence_guard_check,
    )
    require(
        transition_sequence_guard_check[
            "evidence_package_transition_sequence_guard_fingerprint_computed"
        ]
        == all_transition_sequence_guard_fingerprint,
        transition_sequence_guard_check,
    )
    require(
        transition_sequence_guard_check[
            "evidence_package_transition_sequence_guard_consistency_check_passed"
        ]
        is True,
        transition_sequence_guard_check,
    )
    assert_evidence_package_transition_sequence_guard(
        transition_sequence_guard_check,
        5,
        REQUIRED_ARTIFACTS,
        requested=False,
    )
    assert_closed_public_state(transition_sequence_guard_check)

    code, transition_first_step_handoff = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--evidence-package-transition-first-step-handoff",
        "--json",
    ])
    require(code == 0, "evidence package transition first-step handoff for all artifacts should pass")
    assert_evidence_package_transition_first_step_handoff(
        transition_first_step_handoff,
        5,
        REQUIRED_ARTIFACTS,
        requested=True,
    )
    assert_closed_public_state(transition_first_step_handoff)
    all_transition_first_step_handoff_fingerprint = transition_first_step_handoff[
        "receipt_artifact_evidence_package_transition_first_step_handoff"
    ]["evidence_package_transition_first_step_handoff_fingerprint"]

    code, single_transition_first_step_handoff = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "operator_approval_record",
        "--evidence-package-transition-first-step-handoff",
        "--json",
    ])
    require(code == 0, "single evidence package transition first-step handoff should pass")
    assert_evidence_package_transition_first_step_handoff(
        single_transition_first_step_handoff,
        1,
        {"operator_approval_record"},
        requested=True,
    )
    assert_closed_public_state(single_transition_first_step_handoff)
    single_transition_first_step_handoff_fingerprint = single_transition_first_step_handoff[
        "receipt_artifact_evidence_package_transition_first_step_handoff"
    ]["evidence_package_transition_first_step_handoff_fingerprint"]

    code, transition_first_step_handoff_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--evidence-package-transition-first-step-handoff-check",
        "--evidence-package-transition-first-step-handoff-fingerprint",
        all_transition_first_step_handoff_fingerprint,
        "--json",
    ])
    require(code == 0, "evidence package transition first-step handoff check should pass")
    require(
        transition_first_step_handoff_check[
            "artifact_evidence_package_transition_first_step_handoff_check_requested"
        ]
        is True,
        transition_first_step_handoff_check,
    )
    require(
        transition_first_step_handoff_check[
            "evidence_package_transition_first_step_handoff_fingerprint_supplied"
        ]
        is True,
        transition_first_step_handoff_check,
    )
    require(
        transition_first_step_handoff_check[
            "evidence_package_transition_first_step_handoff_fingerprint_input"
        ]
        == all_transition_first_step_handoff_fingerprint,
        transition_first_step_handoff_check,
    )
    require(
        transition_first_step_handoff_check[
            "evidence_package_transition_first_step_handoff_fingerprint_computed"
        ]
        == all_transition_first_step_handoff_fingerprint,
        transition_first_step_handoff_check,
    )
    require(
        transition_first_step_handoff_check[
            "evidence_package_transition_first_step_handoff_consistency_check_passed"
        ]
        is True,
        transition_first_step_handoff_check,
    )
    assert_evidence_package_transition_first_step_handoff(
        transition_first_step_handoff_check,
        5,
        REQUIRED_ARTIFACTS,
        requested=False,
    )
    assert_closed_public_state(transition_first_step_handoff_check)

    code, single_transition_first_step_handoff_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "operator_approval_record",
        "--evidence-package-transition-first-step-handoff-check",
        "--evidence-package-transition-first-step-handoff-fingerprint",
        single_transition_first_step_handoff_fingerprint,
        "--json",
    ])
    require(code == 0, "single evidence package transition first-step handoff check should pass")
    require(
        single_transition_first_step_handoff_check[
            "artifact_evidence_package_transition_first_step_handoff_check_requested"
        ]
        is True,
        single_transition_first_step_handoff_check,
    )
    require(
        single_transition_first_step_handoff_check[
            "evidence_package_transition_first_step_handoff_fingerprint_computed"
        ]
        == single_transition_first_step_handoff_fingerprint,
        single_transition_first_step_handoff_check,
    )
    require(
        single_transition_first_step_handoff_check[
            "evidence_package_transition_first_step_handoff_consistency_check_passed"
        ]
        is True,
        single_transition_first_step_handoff_check,
    )
    assert_evidence_package_transition_first_step_handoff(
        single_transition_first_step_handoff_check,
        1,
        {"operator_approval_record"},
        requested=False,
    )
    assert_closed_public_state(single_transition_first_step_handoff_check)

    code, transition_second_step_truth_validation = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--evidence-package-transition-second-step-truth-validation",
        "--json",
    ])
    require(code == 0, "evidence package transition second-step truth-validation for all artifacts should pass")
    assert_evidence_package_transition_second_step_truth_validation(
        transition_second_step_truth_validation,
        5,
        REQUIRED_ARTIFACTS,
        requested=True,
    )
    assert_closed_public_state(transition_second_step_truth_validation)
    all_transition_second_step_truth_validation_fingerprint = transition_second_step_truth_validation[
        "receipt_artifact_evidence_package_transition_second_step_truth_validation"
    ]["evidence_package_transition_second_step_truth_validation_fingerprint"]

    code, single_transition_second_step_truth_validation = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "operator_approval_record",
        "--evidence-package-transition-second-step-truth-validation",
        "--json",
    ])
    require(code == 0, "single evidence package transition second-step truth-validation should pass")
    assert_evidence_package_transition_second_step_truth_validation(
        single_transition_second_step_truth_validation,
        1,
        {"operator_approval_record"},
        requested=True,
    )
    assert_closed_public_state(single_transition_second_step_truth_validation)
    single_transition_second_step_truth_validation_fingerprint = single_transition_second_step_truth_validation[
        "receipt_artifact_evidence_package_transition_second_step_truth_validation"
    ]["evidence_package_transition_second_step_truth_validation_fingerprint"]

    code, transition_second_step_truth_validation_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--evidence-package-transition-second-step-truth-validation-check",
        "--evidence-package-transition-second-step-truth-validation-fingerprint",
        all_transition_second_step_truth_validation_fingerprint,
        "--json",
    ])
    require(code == 0, "evidence package transition second-step truth-validation check should pass")
    require(
        transition_second_step_truth_validation_check[
            "artifact_evidence_package_transition_second_step_truth_validation_check_requested"
        ]
        is True,
        transition_second_step_truth_validation_check,
    )
    require(
        transition_second_step_truth_validation_check[
            "evidence_package_transition_second_step_truth_validation_fingerprint_supplied"
        ]
        is True,
        transition_second_step_truth_validation_check,
    )
    require(
        transition_second_step_truth_validation_check[
            "evidence_package_transition_second_step_truth_validation_fingerprint_input"
        ]
        == all_transition_second_step_truth_validation_fingerprint,
        transition_second_step_truth_validation_check,
    )
    require(
        transition_second_step_truth_validation_check[
            "evidence_package_transition_second_step_truth_validation_fingerprint_computed"
        ]
        == all_transition_second_step_truth_validation_fingerprint,
        transition_second_step_truth_validation_check,
    )
    require(
        transition_second_step_truth_validation_check[
            "evidence_package_transition_second_step_truth_validation_consistency_check_passed"
        ]
        is True,
        transition_second_step_truth_validation_check,
    )
    assert_evidence_package_transition_second_step_truth_validation(
        transition_second_step_truth_validation_check,
        5,
        REQUIRED_ARTIFACTS,
        requested=False,
    )
    assert_closed_public_state(transition_second_step_truth_validation_check)

    code, single_transition_second_step_truth_validation_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "operator_approval_record",
        "--evidence-package-transition-second-step-truth-validation-check",
        "--evidence-package-transition-second-step-truth-validation-fingerprint",
        single_transition_second_step_truth_validation_fingerprint,
        "--json",
    ])
    require(code == 0, "single evidence package transition second-step truth-validation check should pass")
    require(
        single_transition_second_step_truth_validation_check[
            "artifact_evidence_package_transition_second_step_truth_validation_check_requested"
        ]
        is True,
        single_transition_second_step_truth_validation_check,
    )
    require(
        single_transition_second_step_truth_validation_check[
            "evidence_package_transition_second_step_truth_validation_fingerprint_computed"
        ]
        == single_transition_second_step_truth_validation_fingerprint,
        single_transition_second_step_truth_validation_check,
    )
    require(
        single_transition_second_step_truth_validation_check[
            "evidence_package_transition_second_step_truth_validation_consistency_check_passed"
        ]
        is True,
        single_transition_second_step_truth_validation_check,
    )
    assert_evidence_package_transition_second_step_truth_validation(
        single_transition_second_step_truth_validation_check,
        1,
        {"operator_approval_record"},
        requested=False,
    )
    assert_closed_public_state(single_transition_second_step_truth_validation_check)

    code, transition_third_step_acceptance = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--evidence-package-transition-third-step-acceptance",
        "--json",
    ])
    require(code == 0, "evidence package transition third-step acceptance for all artifacts should pass")
    assert_evidence_package_transition_third_step_acceptance(
        transition_third_step_acceptance,
        5,
        REQUIRED_ARTIFACTS,
        requested=True,
    )
    assert_closed_public_state(transition_third_step_acceptance)
    all_transition_third_step_acceptance_fingerprint = transition_third_step_acceptance[
        "receipt_artifact_evidence_package_transition_third_step_acceptance"
    ]["evidence_package_transition_third_step_acceptance_fingerprint"]

    code, single_transition_third_step_acceptance = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "operator_approval_record",
        "--evidence-package-transition-third-step-acceptance",
        "--json",
    ])
    require(code == 0, "single evidence package transition third-step acceptance should pass")
    assert_evidence_package_transition_third_step_acceptance(
        single_transition_third_step_acceptance,
        1,
        {"operator_approval_record"},
        requested=True,
    )
    assert_closed_public_state(single_transition_third_step_acceptance)
    single_transition_third_step_acceptance_fingerprint = single_transition_third_step_acceptance[
        "receipt_artifact_evidence_package_transition_third_step_acceptance"
    ]["evidence_package_transition_third_step_acceptance_fingerprint"]

    code, transition_third_step_acceptance_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--evidence-package-transition-third-step-acceptance-check",
        "--evidence-package-transition-third-step-acceptance-fingerprint",
        all_transition_third_step_acceptance_fingerprint,
        "--json",
    ])
    require(code == 0, "evidence package transition third-step acceptance check should pass")
    require(
        transition_third_step_acceptance_check[
            "artifact_evidence_package_transition_third_step_acceptance_check_requested"
        ]
        is True,
        transition_third_step_acceptance_check,
    )
    require(
        transition_third_step_acceptance_check[
            "evidence_package_transition_third_step_acceptance_fingerprint_supplied"
        ]
        is True,
        transition_third_step_acceptance_check,
    )
    require(
        transition_third_step_acceptance_check[
            "evidence_package_transition_third_step_acceptance_fingerprint_input"
        ]
        == all_transition_third_step_acceptance_fingerprint,
        transition_third_step_acceptance_check,
    )
    require(
        transition_third_step_acceptance_check[
            "evidence_package_transition_third_step_acceptance_fingerprint_computed"
        ]
        == all_transition_third_step_acceptance_fingerprint,
        transition_third_step_acceptance_check,
    )
    require(
        transition_third_step_acceptance_check[
            "evidence_package_transition_third_step_acceptance_consistency_check_passed"
        ]
        is True,
        transition_third_step_acceptance_check,
    )
    assert_evidence_package_transition_third_step_acceptance(
        transition_third_step_acceptance_check,
        5,
        REQUIRED_ARTIFACTS,
        requested=False,
    )
    assert_closed_public_state(transition_third_step_acceptance_check)

    code, single_transition_third_step_acceptance_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "operator_approval_record",
        "--evidence-package-transition-third-step-acceptance-check",
        "--evidence-package-transition-third-step-acceptance-fingerprint",
        single_transition_third_step_acceptance_fingerprint,
        "--json",
    ])
    require(code == 0, "single evidence package transition third-step acceptance check should pass")
    require(
        single_transition_third_step_acceptance_check[
            "artifact_evidence_package_transition_third_step_acceptance_check_requested"
        ]
        is True,
        single_transition_third_step_acceptance_check,
    )
    require(
        single_transition_third_step_acceptance_check[
            "evidence_package_transition_third_step_acceptance_fingerprint_computed"
        ]
        == single_transition_third_step_acceptance_fingerprint,
        single_transition_third_step_acceptance_check,
    )
    require(
        single_transition_third_step_acceptance_check[
            "evidence_package_transition_third_step_acceptance_consistency_check_passed"
        ]
        is True,
        single_transition_third_step_acceptance_check,
    )
    assert_evidence_package_transition_third_step_acceptance(
        single_transition_third_step_acceptance_check,
        1,
        {"operator_approval_record"},
        requested=False,
    )
    assert_closed_public_state(single_transition_third_step_acceptance_check)

    code, transition_fourth_step_approval = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--evidence-package-transition-fourth-step-approval",
        "--json",
    ])
    require(code == 0, "evidence package transition fourth-step approval for all artifacts should pass")
    assert_evidence_package_transition_fourth_step_approval(
        transition_fourth_step_approval,
        5,
        REQUIRED_ARTIFACTS,
        requested=True,
    )
    assert_closed_public_state(transition_fourth_step_approval)
    all_transition_fourth_step_approval_fingerprint = transition_fourth_step_approval[
        "receipt_artifact_evidence_package_transition_fourth_step_approval"
    ]["evidence_package_transition_fourth_step_approval_fingerprint"]

    code, single_transition_fourth_step_approval = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "operator_approval_record",
        "--evidence-package-transition-fourth-step-approval",
        "--json",
    ])
    require(code == 0, "single evidence package transition fourth-step approval should pass")
    assert_evidence_package_transition_fourth_step_approval(
        single_transition_fourth_step_approval,
        1,
        {"operator_approval_record"},
        requested=True,
    )
    assert_closed_public_state(single_transition_fourth_step_approval)
    single_transition_fourth_step_approval_fingerprint = single_transition_fourth_step_approval[
        "receipt_artifact_evidence_package_transition_fourth_step_approval"
    ]["evidence_package_transition_fourth_step_approval_fingerprint"]

    code, transition_fourth_step_approval_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--evidence-package-transition-fourth-step-approval-check",
        "--evidence-package-transition-fourth-step-approval-fingerprint",
        all_transition_fourth_step_approval_fingerprint,
        "--json",
    ])
    require(code == 0, "evidence package transition fourth-step approval check should pass")
    require(
        transition_fourth_step_approval_check[
            "artifact_evidence_package_transition_fourth_step_approval_check_requested"
        ]
        is True,
        transition_fourth_step_approval_check,
    )
    require(
        transition_fourth_step_approval_check[
            "evidence_package_transition_fourth_step_approval_fingerprint_supplied"
        ]
        is True,
        transition_fourth_step_approval_check,
    )
    require(
        transition_fourth_step_approval_check[
            "evidence_package_transition_fourth_step_approval_fingerprint_input"
        ]
        == all_transition_fourth_step_approval_fingerprint,
        transition_fourth_step_approval_check,
    )
    require(
        transition_fourth_step_approval_check[
            "evidence_package_transition_fourth_step_approval_fingerprint_computed"
        ]
        == all_transition_fourth_step_approval_fingerprint,
        transition_fourth_step_approval_check,
    )
    require(
        transition_fourth_step_approval_check[
            "evidence_package_transition_fourth_step_approval_consistency_check_passed"
        ]
        is True,
        transition_fourth_step_approval_check,
    )
    assert_evidence_package_transition_fourth_step_approval(
        transition_fourth_step_approval_check,
        5,
        REQUIRED_ARTIFACTS,
        requested=False,
    )
    assert_closed_public_state(transition_fourth_step_approval_check)

    code, single_transition_fourth_step_approval_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "operator_approval_record",
        "--evidence-package-transition-fourth-step-approval-check",
        "--evidence-package-transition-fourth-step-approval-fingerprint",
        single_transition_fourth_step_approval_fingerprint,
        "--json",
    ])
    require(code == 0, "single evidence package transition fourth-step approval check should pass")
    require(
        single_transition_fourth_step_approval_check[
            "artifact_evidence_package_transition_fourth_step_approval_check_requested"
        ]
        is True,
        single_transition_fourth_step_approval_check,
    )
    require(
        single_transition_fourth_step_approval_check[
            "evidence_package_transition_fourth_step_approval_fingerprint_computed"
        ]
        == single_transition_fourth_step_approval_fingerprint,
        single_transition_fourth_step_approval_check,
    )
    require(
        single_transition_fourth_step_approval_check[
            "evidence_package_transition_fourth_step_approval_consistency_check_passed"
        ]
        is True,
        single_transition_fourth_step_approval_check,
    )
    assert_evidence_package_transition_fourth_step_approval(
        single_transition_fourth_step_approval_check,
        1,
        {"operator_approval_record"},
        requested=False,
    )
    assert_closed_public_state(single_transition_fourth_step_approval_check)

    code, transition_fifth_step_persistence = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--evidence-package-transition-fifth-step-persistence",
        "--json",
    ])
    require(code == 0, "evidence package transition fifth-step persistence for all artifacts should pass")
    assert_evidence_package_transition_fifth_step_persistence(
        transition_fifth_step_persistence,
        5,
        REQUIRED_ARTIFACTS,
        requested=True,
    )
    assert_closed_public_state(transition_fifth_step_persistence)
    all_transition_fifth_step_persistence_fingerprint = transition_fifth_step_persistence[
        "receipt_artifact_evidence_package_transition_fifth_step_persistence"
    ]["evidence_package_transition_fifth_step_persistence_fingerprint"]

    code, single_transition_fifth_step_persistence = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "operator_approval_record",
        "--evidence-package-transition-fifth-step-persistence",
        "--json",
    ])
    require(code == 0, "single evidence package transition fifth-step persistence should pass")
    assert_evidence_package_transition_fifth_step_persistence(
        single_transition_fifth_step_persistence,
        1,
        {"operator_approval_record"},
        requested=True,
    )
    assert_closed_public_state(single_transition_fifth_step_persistence)
    single_transition_fifth_step_persistence_fingerprint = single_transition_fifth_step_persistence[
        "receipt_artifact_evidence_package_transition_fifth_step_persistence"
    ]["evidence_package_transition_fifth_step_persistence_fingerprint"]

    code, transition_fifth_step_persistence_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--evidence-package-transition-fifth-step-persistence-check",
        "--evidence-package-transition-fifth-step-persistence-fingerprint",
        all_transition_fifth_step_persistence_fingerprint,
        "--json",
    ])
    require(code == 0, "evidence package transition fifth-step persistence check should pass")
    require(
        transition_fifth_step_persistence_check[
            "artifact_evidence_package_transition_fifth_step_persistence_check_requested"
        ]
        is True,
        transition_fifth_step_persistence_check,
    )
    require(
        transition_fifth_step_persistence_check[
            "evidence_package_transition_fifth_step_persistence_fingerprint_supplied"
        ]
        is True,
        transition_fifth_step_persistence_check,
    )
    require(
        transition_fifth_step_persistence_check[
            "evidence_package_transition_fifth_step_persistence_fingerprint_input"
        ]
        == all_transition_fifth_step_persistence_fingerprint,
        transition_fifth_step_persistence_check,
    )
    require(
        transition_fifth_step_persistence_check[
            "evidence_package_transition_fifth_step_persistence_fingerprint_computed"
        ]
        == all_transition_fifth_step_persistence_fingerprint,
        transition_fifth_step_persistence_check,
    )
    require(
        transition_fifth_step_persistence_check[
            "evidence_package_transition_fifth_step_persistence_consistency_check_passed"
        ]
        is True,
        transition_fifth_step_persistence_check,
    )
    assert_evidence_package_transition_fifth_step_persistence(
        transition_fifth_step_persistence_check,
        5,
        REQUIRED_ARTIFACTS,
        requested=False,
    )
    assert_closed_public_state(transition_fifth_step_persistence_check)

    code, single_transition_fifth_step_persistence_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "operator_approval_record",
        "--evidence-package-transition-fifth-step-persistence-check",
        "--evidence-package-transition-fifth-step-persistence-fingerprint",
        single_transition_fifth_step_persistence_fingerprint,
        "--json",
    ])
    require(code == 0, "single evidence package transition fifth-step persistence check should pass")
    require(
        single_transition_fifth_step_persistence_check[
            "artifact_evidence_package_transition_fifth_step_persistence_check_requested"
        ]
        is True,
        single_transition_fifth_step_persistence_check,
    )
    require(
        single_transition_fifth_step_persistence_check[
            "evidence_package_transition_fifth_step_persistence_fingerprint_computed"
        ]
        == single_transition_fifth_step_persistence_fingerprint,
        single_transition_fifth_step_persistence_check,
    )
    require(
        single_transition_fifth_step_persistence_check[
            "evidence_package_transition_fifth_step_persistence_consistency_check_passed"
        ]
        is True,
        single_transition_fifth_step_persistence_check,
    )
    assert_evidence_package_transition_fifth_step_persistence(
        single_transition_fifth_step_persistence_check,
        1,
        {"operator_approval_record"},
        requested=False,
    )
    assert_closed_public_state(single_transition_fifth_step_persistence_check)

    code, transition_sixth_step_release_gate_rerun = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--evidence-package-transition-sixth-step-release-gate-rerun",
        "--json",
    ])
    require(code == 0, "evidence package transition sixth-step release gate rerun for all artifacts should pass")
    assert_evidence_package_transition_sixth_step_release_gate_rerun(
        transition_sixth_step_release_gate_rerun,
        5,
        REQUIRED_ARTIFACTS,
        requested=True,
    )
    assert_closed_public_state(transition_sixth_step_release_gate_rerun)
    all_transition_sixth_step_release_gate_rerun_fingerprint = transition_sixth_step_release_gate_rerun[
        "receipt_artifact_evidence_package_transition_sixth_step_release_gate_rerun"
    ]["evidence_package_transition_sixth_step_release_gate_rerun_fingerprint"]

    code, single_transition_sixth_step_release_gate_rerun = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "operator_approval_record",
        "--evidence-package-transition-sixth-step-release-gate-rerun",
        "--json",
    ])
    require(code == 0, "single evidence package transition sixth-step release gate rerun should pass")
    assert_evidence_package_transition_sixth_step_release_gate_rerun(
        single_transition_sixth_step_release_gate_rerun,
        1,
        {"operator_approval_record"},
        requested=True,
    )
    assert_closed_public_state(single_transition_sixth_step_release_gate_rerun)
    single_transition_sixth_step_release_gate_rerun_fingerprint = single_transition_sixth_step_release_gate_rerun[
        "receipt_artifact_evidence_package_transition_sixth_step_release_gate_rerun"
    ]["evidence_package_transition_sixth_step_release_gate_rerun_fingerprint"]

    code, transition_sixth_step_release_gate_rerun_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--evidence-package-transition-sixth-step-release-gate-rerun-check",
        "--evidence-package-transition-sixth-step-release-gate-rerun-fingerprint",
        all_transition_sixth_step_release_gate_rerun_fingerprint,
        "--json",
    ])
    require(code == 0, "evidence package transition sixth-step release gate rerun check should pass")
    require(
        transition_sixth_step_release_gate_rerun_check[
            "artifact_evidence_package_transition_sixth_step_release_gate_rerun_check_requested"
        ]
        is True,
        transition_sixth_step_release_gate_rerun_check,
    )
    require(
        transition_sixth_step_release_gate_rerun_check[
            "evidence_package_transition_sixth_step_release_gate_rerun_fingerprint_supplied"
        ]
        is True,
        transition_sixth_step_release_gate_rerun_check,
    )
    require(
        transition_sixth_step_release_gate_rerun_check[
            "evidence_package_transition_sixth_step_release_gate_rerun_fingerprint_input"
        ]
        == all_transition_sixth_step_release_gate_rerun_fingerprint,
        transition_sixth_step_release_gate_rerun_check,
    )
    require(
        transition_sixth_step_release_gate_rerun_check[
            "evidence_package_transition_sixth_step_release_gate_rerun_fingerprint_computed"
        ]
        == all_transition_sixth_step_release_gate_rerun_fingerprint,
        transition_sixth_step_release_gate_rerun_check,
    )
    require(
        transition_sixth_step_release_gate_rerun_check[
            "evidence_package_transition_sixth_step_release_gate_rerun_consistency_check_passed"
        ]
        is True,
        transition_sixth_step_release_gate_rerun_check,
    )
    assert_evidence_package_transition_sixth_step_release_gate_rerun(
        transition_sixth_step_release_gate_rerun_check,
        5,
        REQUIRED_ARTIFACTS,
        requested=False,
    )
    assert_closed_public_state(transition_sixth_step_release_gate_rerun_check)

    code, single_transition_sixth_step_release_gate_rerun_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "operator_approval_record",
        "--evidence-package-transition-sixth-step-release-gate-rerun-check",
        "--evidence-package-transition-sixth-step-release-gate-rerun-fingerprint",
        single_transition_sixth_step_release_gate_rerun_fingerprint,
        "--json",
    ])
    require(code == 0, "single evidence package transition sixth-step release gate rerun check should pass")
    require(
        single_transition_sixth_step_release_gate_rerun_check[
            "artifact_evidence_package_transition_sixth_step_release_gate_rerun_check_requested"
        ]
        is True,
        single_transition_sixth_step_release_gate_rerun_check,
    )
    require(
        single_transition_sixth_step_release_gate_rerun_check[
            "evidence_package_transition_sixth_step_release_gate_rerun_fingerprint_computed"
        ]
        == single_transition_sixth_step_release_gate_rerun_fingerprint,
        single_transition_sixth_step_release_gate_rerun_check,
    )
    require(
        single_transition_sixth_step_release_gate_rerun_check[
            "evidence_package_transition_sixth_step_release_gate_rerun_consistency_check_passed"
        ]
        is True,
        single_transition_sixth_step_release_gate_rerun_check,
    )
    assert_evidence_package_transition_sixth_step_release_gate_rerun(
        single_transition_sixth_step_release_gate_rerun_check,
        1,
        {"operator_approval_record"},
        requested=False,
    )
    assert_closed_public_state(single_transition_sixth_step_release_gate_rerun_check)

    code, transition_seventh_step_release_gate_rerun_record = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--evidence-package-transition-seventh-step-release-gate-rerun-record",
        "--json",
    ])
    require(code == 0, "evidence package transition seventh-step release gate rerun record for all artifacts should pass")
    assert_evidence_package_transition_seventh_step_release_gate_rerun_record(
        transition_seventh_step_release_gate_rerun_record,
        5,
        REQUIRED_ARTIFACTS,
        requested=True,
    )
    assert_closed_public_state(transition_seventh_step_release_gate_rerun_record)
    all_transition_seventh_step_release_gate_rerun_record_fingerprint = transition_seventh_step_release_gate_rerun_record[
        "receipt_artifact_evidence_package_transition_seventh_step_release_gate_rerun_record"
    ]["evidence_package_transition_seventh_step_release_gate_rerun_record_fingerprint"]

    code, single_transition_seventh_step_release_gate_rerun_record = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "operator_approval_record",
        "--evidence-package-transition-seventh-step-release-gate-rerun-record",
        "--json",
    ])
    require(code == 0, "single evidence package transition seventh-step release gate rerun record should pass")
    assert_evidence_package_transition_seventh_step_release_gate_rerun_record(
        single_transition_seventh_step_release_gate_rerun_record,
        1,
        {"operator_approval_record"},
        requested=True,
    )
    assert_closed_public_state(single_transition_seventh_step_release_gate_rerun_record)
    single_transition_seventh_step_release_gate_rerun_record_fingerprint = single_transition_seventh_step_release_gate_rerun_record[
        "receipt_artifact_evidence_package_transition_seventh_step_release_gate_rerun_record"
    ]["evidence_package_transition_seventh_step_release_gate_rerun_record_fingerprint"]

    code, transition_seventh_step_release_gate_rerun_record_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--evidence-package-transition-seventh-step-release-gate-rerun-record-check",
        "--evidence-package-transition-seventh-step-release-gate-rerun-record-fingerprint",
        all_transition_seventh_step_release_gate_rerun_record_fingerprint,
        "--json",
    ])
    require(code == 0, "evidence package transition seventh-step release gate rerun record check should pass")
    require(
        transition_seventh_step_release_gate_rerun_record_check[
            "artifact_evidence_package_transition_seventh_step_release_gate_rerun_record_check_requested"
        ]
        is True,
        transition_seventh_step_release_gate_rerun_record_check,
    )
    require(
        transition_seventh_step_release_gate_rerun_record_check[
            "evidence_package_transition_seventh_step_release_gate_rerun_record_fingerprint_supplied"
        ]
        is True,
        transition_seventh_step_release_gate_rerun_record_check,
    )
    require(
        transition_seventh_step_release_gate_rerun_record_check[
            "evidence_package_transition_seventh_step_release_gate_rerun_record_fingerprint_input"
        ]
        == all_transition_seventh_step_release_gate_rerun_record_fingerprint,
        transition_seventh_step_release_gate_rerun_record_check,
    )
    require(
        transition_seventh_step_release_gate_rerun_record_check[
            "evidence_package_transition_seventh_step_release_gate_rerun_record_fingerprint_computed"
        ]
        == all_transition_seventh_step_release_gate_rerun_record_fingerprint,
        transition_seventh_step_release_gate_rerun_record_check,
    )
    require(
        transition_seventh_step_release_gate_rerun_record_check[
            "evidence_package_transition_seventh_step_release_gate_rerun_record_consistency_check_passed"
        ]
        is True,
        transition_seventh_step_release_gate_rerun_record_check,
    )
    assert_evidence_package_transition_seventh_step_release_gate_rerun_record(
        transition_seventh_step_release_gate_rerun_record_check,
        5,
        REQUIRED_ARTIFACTS,
        requested=False,
    )
    assert_closed_public_state(transition_seventh_step_release_gate_rerun_record_check)

    code, single_transition_seventh_step_release_gate_rerun_record_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "operator_approval_record",
        "--evidence-package-transition-seventh-step-release-gate-rerun-record-check",
        "--evidence-package-transition-seventh-step-release-gate-rerun-record-fingerprint",
        single_transition_seventh_step_release_gate_rerun_record_fingerprint,
        "--json",
    ])
    require(code == 0, "single evidence package transition seventh-step release gate rerun record check should pass")
    require(
        single_transition_seventh_step_release_gate_rerun_record_check[
            "artifact_evidence_package_transition_seventh_step_release_gate_rerun_record_check_requested"
        ]
        is True,
        single_transition_seventh_step_release_gate_rerun_record_check,
    )
    require(
        single_transition_seventh_step_release_gate_rerun_record_check[
            "evidence_package_transition_seventh_step_release_gate_rerun_record_fingerprint_computed"
        ]
        == single_transition_seventh_step_release_gate_rerun_record_fingerprint,
        single_transition_seventh_step_release_gate_rerun_record_check,
    )
    require(
        single_transition_seventh_step_release_gate_rerun_record_check[
            "evidence_package_transition_seventh_step_release_gate_rerun_record_consistency_check_passed"
        ]
        is True,
        single_transition_seventh_step_release_gate_rerun_record_check,
    )
    assert_evidence_package_transition_seventh_step_release_gate_rerun_record(
        single_transition_seventh_step_release_gate_rerun_record_check,
        1,
        {"operator_approval_record"},
        requested=False,
    )
    assert_closed_public_state(single_transition_seventh_step_release_gate_rerun_record_check)

    code, release_readiness = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--evidence-package-release-readiness",
        "--json",
    ])
    require(code == 0, "evidence package release readiness for all artifacts should pass")
    assert_evidence_package_release_readiness(
        release_readiness,
        5,
        REQUIRED_ARTIFACTS,
        requested=True,
    )
    assert_closed_public_state(release_readiness)
    all_release_readiness_fingerprint = release_readiness[
        "receipt_artifact_evidence_package_release_readiness"
    ]["evidence_package_release_readiness_fingerprint"]

    code, single_release_readiness = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "operator_approval_record",
        "--evidence-package-release-readiness",
        "--json",
    ])
    require(code == 0, "single evidence package release readiness should pass")
    assert_evidence_package_release_readiness(
        single_release_readiness,
        1,
        {"operator_approval_record"},
        requested=True,
    )
    assert_closed_public_state(single_release_readiness)
    single_release_readiness_fingerprint = single_release_readiness[
        "receipt_artifact_evidence_package_release_readiness"
    ]["evidence_package_release_readiness_fingerprint"]

    code, release_readiness_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--evidence-package-release-readiness-check",
        "--evidence-package-release-readiness-fingerprint",
        all_release_readiness_fingerprint,
        "--json",
    ])
    require(code == 0, "evidence package release readiness check should pass")
    require(
        release_readiness_check["artifact_evidence_package_release_readiness_check_requested"]
        is True,
        release_readiness_check,
    )
    require(
        release_readiness_check["evidence_package_release_readiness_fingerprint_supplied"]
        is True,
        release_readiness_check,
    )
    require(
        release_readiness_check["evidence_package_release_readiness_fingerprint_input"]
        == all_release_readiness_fingerprint,
        release_readiness_check,
    )
    require(
        release_readiness_check["evidence_package_release_readiness_fingerprint_computed"]
        == all_release_readiness_fingerprint,
        release_readiness_check,
    )
    require(
        release_readiness_check["evidence_package_release_readiness_consistency_check_passed"]
        is True,
        release_readiness_check,
    )
    assert_evidence_package_release_readiness(
        release_readiness_check,
        5,
        REQUIRED_ARTIFACTS,
        requested=False,
    )
    assert_closed_public_state(release_readiness_check)

    code, single_release_readiness_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "operator_approval_record",
        "--evidence-package-release-readiness-check",
        "--evidence-package-release-readiness-fingerprint",
        single_release_readiness_fingerprint,
        "--json",
    ])
    require(code == 0, "single evidence package release readiness check should pass")
    require(
        single_release_readiness_check[
            "artifact_evidence_package_release_readiness_check_requested"
        ]
        is True,
        single_release_readiness_check,
    )
    require(
        single_release_readiness_check[
            "evidence_package_release_readiness_fingerprint_computed"
        ]
        == single_release_readiness_fingerprint,
        single_release_readiness_check,
    )
    require(
        single_release_readiness_check[
            "evidence_package_release_readiness_consistency_check_passed"
        ]
        is True,
        single_release_readiness_check,
    )
    assert_evidence_package_release_readiness(
        single_release_readiness_check,
        1,
        {"operator_approval_record"},
        requested=False,
    )
    assert_closed_public_state(single_release_readiness_check)

    code, single_evidence_status_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "public_route_behavior_test_report",
        "--evidence-package-status-check",
        "--evidence-package-status-fingerprint",
        single_evidence_package_status_fingerprint,
        "--json",
    ])
    require(code == 0, "single evidence package status consistency check should pass")
    require(
        single_evidence_status_check["artifact_evidence_package_status_check_requested"] is True,
        single_evidence_status_check,
    )
    require(
        single_evidence_status_check["evidence_package_status_fingerprint_computed"]
        == single_evidence_package_status_fingerprint,
        single_evidence_status_check,
    )
    require(
        single_evidence_status_check["evidence_package_status_consistency_check_passed"] is True,
        single_evidence_status_check,
    )
    assert_evidence_package_status(
        single_evidence_status_check,
        1,
        {"public_route_behavior_test_report"},
        requested=False,
    )
    assert_closed_public_state(single_evidence_status_check)

    code, single_transition_audit_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "public_redaction_audit_report",
        "--evidence-package-transition-audit-check",
        "--evidence-package-transition-audit-fingerprint",
        single_transition_audit_fingerprint,
        "--json",
    ])
    require(code == 0, "single evidence package transition audit consistency check should pass")
    require(
        single_transition_audit_check[
            "artifact_evidence_package_transition_audit_check_requested"
        ]
        is True,
        single_transition_audit_check,
    )
    require(
        single_transition_audit_check["evidence_package_transition_audit_fingerprint_computed"]
        == single_transition_audit_fingerprint,
        single_transition_audit_check,
    )
    require(
        single_transition_audit_check[
            "evidence_package_transition_audit_consistency_check_passed"
        ]
        is True,
        single_transition_audit_check,
    )
    assert_evidence_package_transition_audit(
        single_transition_audit_check,
        1,
        {"public_redaction_audit_report"},
        requested=False,
    )
    assert_evidence_package_transition_sequence_guard(
        single_transition_audit_check,
        1,
        {"public_redaction_audit_report"},
        requested=False,
    )
    assert_closed_public_state(single_transition_audit_check)

    code, single_transition_sequence_guard_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "operator_approval_record",
        "--evidence-package-transition-sequence-guard-check",
        "--evidence-package-transition-sequence-guard-fingerprint",
        single_transition_sequence_guard_fingerprint,
        "--json",
    ])
    require(code == 0, "single evidence package transition sequence guard check should pass")
    require(
        single_transition_sequence_guard_check[
            "artifact_evidence_package_transition_sequence_guard_check_requested"
        ]
        is True,
        single_transition_sequence_guard_check,
    )
    require(
        single_transition_sequence_guard_check[
            "evidence_package_transition_sequence_guard_fingerprint_computed"
        ]
        == single_transition_sequence_guard_fingerprint,
        single_transition_sequence_guard_check,
    )
    require(
        single_transition_sequence_guard_check[
            "evidence_package_transition_sequence_guard_consistency_check_passed"
        ]
        is True,
        single_transition_sequence_guard_check,
    )
    assert_evidence_package_transition_sequence_guard(
        single_transition_sequence_guard_check,
        1,
        {"operator_approval_record"},
        requested=False,
    )
    assert_closed_public_state(single_transition_sequence_guard_check)

    code, manifest_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "manual_operator_command_record",
        "--bundle-manifest-check",
        "--bundle-manifest-fingerprint",
        single_manifest_fingerprint,
        "--json",
    ])
    require(code == 0, "known artifact bundle manifest consistency check should pass")
    require(manifest_check["artifact_bundle_manifest_check_requested"] is True, manifest_check)
    require(manifest_check["bundle_manifest_fingerprint_supplied"] is True, manifest_check)
    require(manifest_check["bundle_manifest_fingerprint_input"] == single_manifest_fingerprint, manifest_check)
    require(manifest_check["bundle_manifest_fingerprint_computed"] == single_manifest_fingerprint, manifest_check)
    require(manifest_check["bundle_manifest_consistency_check_passed"] is True, manifest_check)
    assert_closed_public_state(manifest_check)

    code, checklist = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--readiness-checklist",
        "--json",
    ])
    require(code == 0, "readiness checklist for all artifacts should pass")
    assert_readiness_checklist(checklist, 5, REQUIRED_ARTIFACTS, requested=True)
    assert_closed_public_state(checklist)
    all_readiness_fingerprint = checklist["receipt_artifact_readiness_checklist"][
        "readiness_checklist_fingerprint"
    ]

    code, single_checklist = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "public_200_route_test_report",
        "--readiness-checklist",
        "--json",
    ])
    require(code == 0, "readiness checklist for known artifact should pass")
    assert_readiness_checklist(
        single_checklist,
        1,
        {"public_200_route_test_report"},
        requested=True,
    )
    assert_closed_public_state(single_checklist)
    single_readiness_fingerprint = single_checklist["receipt_artifact_readiness_checklist"][
        "readiness_checklist_fingerprint"
    ]

    code, checklist_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--readiness-checklist-check",
        "--readiness-checklist-fingerprint",
        all_readiness_fingerprint,
        "--json",
    ])
    require(code == 0, "readiness checklist consistency check should pass")
    require(checklist_check["artifact_readiness_checklist_check_requested"] is True, checklist_check)
    require(checklist_check["readiness_checklist_fingerprint_supplied"] is True, checklist_check)
    require(checklist_check["readiness_checklist_fingerprint_input"] == all_readiness_fingerprint, checklist_check)
    require(checklist_check["readiness_checklist_fingerprint_computed"] == all_readiness_fingerprint, checklist_check)
    require(checklist_check["readiness_checklist_consistency_check_passed"] is True, checklist_check)
    assert_closed_public_state(checklist_check)

    code, single_checklist_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "public_200_route_test_report",
        "--readiness-checklist-check",
        "--readiness-checklist-fingerprint",
        single_readiness_fingerprint,
        "--json",
    ])
    require(code == 0, "single readiness checklist consistency check should pass")
    require(single_checklist_check["artifact_readiness_checklist_check_requested"] is True, single_checklist_check)
    require(
        single_checklist_check["readiness_checklist_fingerprint_computed"]
        == single_readiness_fingerprint,
        single_checklist_check,
    )
    require(single_checklist_check["readiness_checklist_consistency_check_passed"] is True, single_checklist_check)
    assert_readiness_checklist(
        single_checklist_check,
        1,
        {"public_200_route_test_report"},
        requested=False,
    )
    assert_closed_public_state(single_checklist_check)

    code, bad_checklist_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "public_200_route_test_report",
        "--readiness-checklist-check",
        "--readiness-checklist-fingerprint",
        "fnv1a64:0000000000000000",
        "--json",
    ])
    require(code == 1, "mismatched readiness checklist fingerprint should fail locally")
    require(bad_checklist_check["artifact_readiness_checklist_check_requested"] is True, bad_checklist_check)
    require(bad_checklist_check["readiness_checklist_fingerprint_supplied"] is True, bad_checklist_check)
    require(
        bad_checklist_check["readiness_checklist_fingerprint_input"]
        == "fnv1a64:0000000000000000",
        bad_checklist_check,
    )
    require(bad_checklist_check["readiness_checklist_fingerprint_computed"] == single_readiness_fingerprint, bad_checklist_check)
    require(bad_checklist_check["readiness_checklist_consistency_check_passed"] is False, bad_checklist_check)
    assert_closed_public_state(bad_checklist_check)

    code, missing_checklist_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--readiness-checklist-check",
        "--json",
    ])
    require(code == 1, "missing readiness checklist fingerprint should fail locally")
    require(missing_checklist_check["artifact_readiness_checklist_check_requested"] is True, missing_checklist_check)
    require(missing_checklist_check["readiness_checklist_fingerprint_supplied"] is False, missing_checklist_check)
    require(missing_checklist_check["readiness_checklist_consistency_check_passed"] is False, missing_checklist_check)
    assert_closed_public_state(missing_checklist_check)

    code, release_summary = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--release-gate-summary",
        "--json",
    ])
    require(code == 0, "release gate summary for all artifacts should pass")
    assert_release_gate_summary(release_summary, 5, REQUIRED_ARTIFACTS, requested=True)
    assert_closed_public_state(release_summary)
    all_release_gate_summary_fingerprint = release_summary[
        "receipt_artifact_release_gate_summary"
    ]["release_gate_summary_fingerprint"]

    code, single_release_summary = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "operator_approval_record",
        "--release-gate-summary",
        "--json",
    ])
    require(code == 0, "release gate summary for known artifact should pass")
    assert_release_gate_summary(
        single_release_summary,
        1,
        {"operator_approval_record"},
        requested=True,
    )
    assert_closed_public_state(single_release_summary)
    single_release_gate_summary_fingerprint = single_release_summary[
        "receipt_artifact_release_gate_summary"
    ]["release_gate_summary_fingerprint"]

    code, release_summary_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--release-gate-summary-check",
        "--release-gate-summary-fingerprint",
        all_release_gate_summary_fingerprint,
        "--json",
    ])
    require(code == 0, "release gate summary consistency check should pass")
    require(
        release_summary_check["artifact_release_gate_summary_check_requested"] is True,
        release_summary_check,
    )
    require(
        release_summary_check["release_gate_summary_fingerprint_supplied"] is True,
        release_summary_check,
    )
    require(
        release_summary_check["release_gate_summary_fingerprint_input"]
        == all_release_gate_summary_fingerprint,
        release_summary_check,
    )
    require(
        release_summary_check["release_gate_summary_fingerprint_computed"]
        == all_release_gate_summary_fingerprint,
        release_summary_check,
    )
    require(
        release_summary_check["release_gate_summary_consistency_check_passed"] is True,
        release_summary_check,
    )
    assert_closed_public_state(release_summary_check)

    code, single_release_summary_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "operator_approval_record",
        "--release-gate-summary-check",
        "--release-gate-summary-fingerprint",
        single_release_gate_summary_fingerprint,
        "--json",
    ])
    require(code == 0, "single release gate summary consistency check should pass")
    require(
        single_release_summary_check["artifact_release_gate_summary_check_requested"] is True,
        single_release_summary_check,
    )
    require(
        single_release_summary_check["release_gate_summary_fingerprint_computed"]
        == single_release_gate_summary_fingerprint,
        single_release_summary_check,
    )
    require(
        single_release_summary_check["release_gate_summary_consistency_check_passed"] is True,
        single_release_summary_check,
    )
    assert_release_gate_summary(
        single_release_summary_check,
        1,
        {"operator_approval_record"},
        requested=False,
    )
    assert_closed_public_state(single_release_summary_check)

    code, bad_release_summary_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "operator_approval_record",
        "--release-gate-summary-check",
        "--release-gate-summary-fingerprint",
        "fnv1a64:0000000000000000",
        "--json",
    ])
    require(code == 1, "mismatched release gate summary fingerprint should fail locally")
    require(
        bad_release_summary_check["artifact_release_gate_summary_check_requested"] is True,
        bad_release_summary_check,
    )
    require(
        bad_release_summary_check["release_gate_summary_fingerprint_supplied"] is True,
        bad_release_summary_check,
    )
    require(
        bad_release_summary_check["release_gate_summary_fingerprint_input"]
        == "fnv1a64:0000000000000000",
        bad_release_summary_check,
    )
    require(
        bad_release_summary_check["release_gate_summary_fingerprint_computed"]
        == single_release_gate_summary_fingerprint,
        bad_release_summary_check,
    )
    require(
        bad_release_summary_check["release_gate_summary_consistency_check_passed"] is False,
        bad_release_summary_check,
    )
    assert_closed_public_state(bad_release_summary_check)

    code, missing_release_summary_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--release-gate-summary-check",
        "--json",
    ])
    require(code == 1, "missing release gate summary fingerprint should fail locally")
    require(
        missing_release_summary_check["artifact_release_gate_summary_check_requested"] is True,
        missing_release_summary_check,
    )
    require(
        missing_release_summary_check["release_gate_summary_fingerprint_supplied"] is False,
        missing_release_summary_check,
    )
    require(
        missing_release_summary_check["release_gate_summary_consistency_check_passed"] is False,
        missing_release_summary_check,
    )
    assert_closed_public_state(missing_release_summary_check)

    code, bad_manifest_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "manual_operator_command_record",
        "--bundle-manifest-check",
        "--bundle-manifest-fingerprint",
        "fnv1a64:0000000000000000",
        "--json",
    ])
    require(code == 1, "mismatched bundle manifest fingerprint should fail locally")
    require(bad_manifest_check["artifact_bundle_manifest_check_requested"] is True, bad_manifest_check)
    require(bad_manifest_check["bundle_manifest_fingerprint_supplied"] is True, bad_manifest_check)
    require(bad_manifest_check["bundle_manifest_fingerprint_input"] == "fnv1a64:0000000000000000", bad_manifest_check)
    require(bad_manifest_check["bundle_manifest_fingerprint_computed"] == single_manifest_fingerprint, bad_manifest_check)
    require(bad_manifest_check["bundle_manifest_consistency_check_passed"] is False, bad_manifest_check)
    assert_closed_public_state(bad_manifest_check)

    code, bad_evidence_status_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "public_route_behavior_test_report",
        "--evidence-package-status-check",
        "--evidence-package-status-fingerprint",
        "fnv1a64:0000000000000000",
        "--json",
    ])
    require(code == 1, "mismatched evidence package status fingerprint should fail locally")
    require(
        bad_evidence_status_check["artifact_evidence_package_status_check_requested"] is True,
        bad_evidence_status_check,
    )
    require(
        bad_evidence_status_check["evidence_package_status_fingerprint_supplied"] is True,
        bad_evidence_status_check,
    )
    require(
        bad_evidence_status_check["evidence_package_status_fingerprint_input"]
        == "fnv1a64:0000000000000000",
        bad_evidence_status_check,
    )
    require(
        bad_evidence_status_check["evidence_package_status_fingerprint_computed"]
        == single_evidence_package_status_fingerprint,
        bad_evidence_status_check,
    )
    require(
        bad_evidence_status_check["evidence_package_status_consistency_check_passed"] is False,
        bad_evidence_status_check,
    )
    assert_closed_public_state(bad_evidence_status_check)

    code, bad_transition_audit_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "public_redaction_audit_report",
        "--evidence-package-transition-audit-check",
        "--evidence-package-transition-audit-fingerprint",
        "fnv1a64:0000000000000000",
        "--json",
    ])
    require(code == 1, "mismatched transition audit fingerprint should fail locally")
    require(
        bad_transition_audit_check[
            "artifact_evidence_package_transition_audit_check_requested"
        ]
        is True,
        bad_transition_audit_check,
    )
    require(
        bad_transition_audit_check["evidence_package_transition_audit_fingerprint_supplied"]
        is True,
        bad_transition_audit_check,
    )
    require(
        bad_transition_audit_check["evidence_package_transition_audit_fingerprint_input"]
        == "fnv1a64:0000000000000000",
        bad_transition_audit_check,
    )
    require(
        bad_transition_audit_check["evidence_package_transition_audit_fingerprint_computed"]
        == single_transition_audit_fingerprint,
        bad_transition_audit_check,
    )
    require(
        bad_transition_audit_check[
            "evidence_package_transition_audit_consistency_check_passed"
        ]
        is False,
        bad_transition_audit_check,
    )
    assert_closed_public_state(bad_transition_audit_check)

    code, bad_transition_sequence_guard_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "operator_approval_record",
        "--evidence-package-transition-sequence-guard-check",
        "--evidence-package-transition-sequence-guard-fingerprint",
        "fnv1a64:0000000000000000",
        "--json",
    ])
    require(code == 1, "mismatched transition sequence guard fingerprint should fail locally")
    require(
        bad_transition_sequence_guard_check[
            "artifact_evidence_package_transition_sequence_guard_check_requested"
        ]
        is True,
        bad_transition_sequence_guard_check,
    )
    require(
        bad_transition_sequence_guard_check[
            "evidence_package_transition_sequence_guard_fingerprint_supplied"
        ]
        is True,
        bad_transition_sequence_guard_check,
    )
    require(
        bad_transition_sequence_guard_check[
            "evidence_package_transition_sequence_guard_fingerprint_input"
        ]
        == "fnv1a64:0000000000000000",
        bad_transition_sequence_guard_check,
    )
    require(
        bad_transition_sequence_guard_check[
            "evidence_package_transition_sequence_guard_fingerprint_computed"
        ]
        == single_transition_sequence_guard_fingerprint,
        bad_transition_sequence_guard_check,
    )
    require(
        bad_transition_sequence_guard_check[
            "evidence_package_transition_sequence_guard_consistency_check_passed"
        ]
        is False,
        bad_transition_sequence_guard_check,
    )
    assert_closed_public_state(bad_transition_sequence_guard_check)

    code, bad_transition_first_step_handoff_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "operator_approval_record",
        "--evidence-package-transition-first-step-handoff-check",
        "--evidence-package-transition-first-step-handoff-fingerprint",
        "fnv1a64:0000000000000000",
        "--json",
    ])
    require(code == 1, "mismatched transition first-step handoff fingerprint should fail locally")
    require(
        bad_transition_first_step_handoff_check[
            "artifact_evidence_package_transition_first_step_handoff_check_requested"
        ]
        is True,
        bad_transition_first_step_handoff_check,
    )
    require(
        bad_transition_first_step_handoff_check[
            "evidence_package_transition_first_step_handoff_fingerprint_supplied"
        ]
        is True,
        bad_transition_first_step_handoff_check,
    )
    require(
        bad_transition_first_step_handoff_check[
            "evidence_package_transition_first_step_handoff_fingerprint_input"
        ]
        == "fnv1a64:0000000000000000",
        bad_transition_first_step_handoff_check,
    )
    require(
        bad_transition_first_step_handoff_check[
            "evidence_package_transition_first_step_handoff_fingerprint_computed"
        ]
        == single_transition_first_step_handoff_fingerprint,
        bad_transition_first_step_handoff_check,
    )
    require(
        bad_transition_first_step_handoff_check[
            "evidence_package_transition_first_step_handoff_consistency_check_passed"
        ]
        is False,
        bad_transition_first_step_handoff_check,
    )
    assert_closed_public_state(bad_transition_first_step_handoff_check)

    code, bad_transition_second_step_truth_validation_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "operator_approval_record",
        "--evidence-package-transition-second-step-truth-validation-check",
        "--evidence-package-transition-second-step-truth-validation-fingerprint",
        "fnv1a64:0000000000000000",
        "--json",
    ])
    require(code == 1, "mismatched transition second-step truth-validation fingerprint should fail locally")
    require(
        bad_transition_second_step_truth_validation_check[
            "artifact_evidence_package_transition_second_step_truth_validation_check_requested"
        ]
        is True,
        bad_transition_second_step_truth_validation_check,
    )
    require(
        bad_transition_second_step_truth_validation_check[
            "evidence_package_transition_second_step_truth_validation_fingerprint_supplied"
        ]
        is True,
        bad_transition_second_step_truth_validation_check,
    )
    require(
        bad_transition_second_step_truth_validation_check[
            "evidence_package_transition_second_step_truth_validation_fingerprint_input"
        ]
        == "fnv1a64:0000000000000000",
        bad_transition_second_step_truth_validation_check,
    )
    require(
        bad_transition_second_step_truth_validation_check[
            "evidence_package_transition_second_step_truth_validation_fingerprint_computed"
        ]
        == single_transition_second_step_truth_validation_fingerprint,
        bad_transition_second_step_truth_validation_check,
    )
    require(
        bad_transition_second_step_truth_validation_check[
            "evidence_package_transition_second_step_truth_validation_consistency_check_passed"
        ]
        is False,
        bad_transition_second_step_truth_validation_check,
    )
    assert_closed_public_state(bad_transition_second_step_truth_validation_check)

    code, bad_transition_third_step_acceptance_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "operator_approval_record",
        "--evidence-package-transition-third-step-acceptance-check",
        "--evidence-package-transition-third-step-acceptance-fingerprint",
        "fnv1a64:0000000000000000",
        "--json",
    ])
    require(code == 1, "mismatched transition third-step acceptance fingerprint should fail locally")
    require(
        bad_transition_third_step_acceptance_check[
            "artifact_evidence_package_transition_third_step_acceptance_check_requested"
        ]
        is True,
        bad_transition_third_step_acceptance_check,
    )
    require(
        bad_transition_third_step_acceptance_check[
            "evidence_package_transition_third_step_acceptance_fingerprint_supplied"
        ]
        is True,
        bad_transition_third_step_acceptance_check,
    )
    require(
        bad_transition_third_step_acceptance_check[
            "evidence_package_transition_third_step_acceptance_fingerprint_input"
        ]
        == "fnv1a64:0000000000000000",
        bad_transition_third_step_acceptance_check,
    )
    require(
        bad_transition_third_step_acceptance_check[
            "evidence_package_transition_third_step_acceptance_fingerprint_computed"
        ]
        == single_transition_third_step_acceptance_fingerprint,
        bad_transition_third_step_acceptance_check,
    )
    require(
        bad_transition_third_step_acceptance_check[
            "evidence_package_transition_third_step_acceptance_consistency_check_passed"
        ]
        is False,
        bad_transition_third_step_acceptance_check,
    )
    assert_closed_public_state(bad_transition_third_step_acceptance_check)

    code, bad_transition_fourth_step_approval_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "operator_approval_record",
        "--evidence-package-transition-fourth-step-approval-check",
        "--evidence-package-transition-fourth-step-approval-fingerprint",
        "fnv1a64:0000000000000000",
        "--json",
    ])
    require(code == 1, "mismatched transition fourth-step approval fingerprint should fail locally")
    require(
        bad_transition_fourth_step_approval_check[
            "artifact_evidence_package_transition_fourth_step_approval_check_requested"
        ]
        is True,
        bad_transition_fourth_step_approval_check,
    )
    require(
        bad_transition_fourth_step_approval_check[
            "evidence_package_transition_fourth_step_approval_fingerprint_supplied"
        ]
        is True,
        bad_transition_fourth_step_approval_check,
    )
    require(
        bad_transition_fourth_step_approval_check[
            "evidence_package_transition_fourth_step_approval_fingerprint_input"
        ]
        == "fnv1a64:0000000000000000",
        bad_transition_fourth_step_approval_check,
    )
    require(
        bad_transition_fourth_step_approval_check[
            "evidence_package_transition_fourth_step_approval_fingerprint_computed"
        ]
        == single_transition_fourth_step_approval_fingerprint,
        bad_transition_fourth_step_approval_check,
    )
    require(
        bad_transition_fourth_step_approval_check[
            "evidence_package_transition_fourth_step_approval_consistency_check_passed"
        ]
        is False,
        bad_transition_fourth_step_approval_check,
    )
    assert_closed_public_state(bad_transition_fourth_step_approval_check)

    code, bad_transition_fifth_step_persistence_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "operator_approval_record",
        "--evidence-package-transition-fifth-step-persistence-check",
        "--evidence-package-transition-fifth-step-persistence-fingerprint",
        "fnv1a64:0000000000000000",
        "--json",
    ])
    require(code == 1, "mismatched transition fifth-step persistence fingerprint should fail locally")
    require(
        bad_transition_fifth_step_persistence_check[
            "artifact_evidence_package_transition_fifth_step_persistence_check_requested"
        ]
        is True,
        bad_transition_fifth_step_persistence_check,
    )
    require(
        bad_transition_fifth_step_persistence_check[
            "evidence_package_transition_fifth_step_persistence_fingerprint_supplied"
        ]
        is True,
        bad_transition_fifth_step_persistence_check,
    )
    require(
        bad_transition_fifth_step_persistence_check[
            "evidence_package_transition_fifth_step_persistence_fingerprint_input"
        ]
        == "fnv1a64:0000000000000000",
        bad_transition_fifth_step_persistence_check,
    )
    require(
        bad_transition_fifth_step_persistence_check[
            "evidence_package_transition_fifth_step_persistence_fingerprint_computed"
        ]
        == single_transition_fifth_step_persistence_fingerprint,
        bad_transition_fifth_step_persistence_check,
    )
    require(
        bad_transition_fifth_step_persistence_check[
            "evidence_package_transition_fifth_step_persistence_consistency_check_passed"
        ]
        is False,
        bad_transition_fifth_step_persistence_check,
    )
    assert_closed_public_state(bad_transition_fifth_step_persistence_check)

    code, bad_transition_sixth_step_release_gate_rerun_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "operator_approval_record",
        "--evidence-package-transition-sixth-step-release-gate-rerun-check",
        "--evidence-package-transition-sixth-step-release-gate-rerun-fingerprint",
        "fnv1a64:0000000000000000",
        "--json",
    ])
    require(code == 1, "mismatched transition sixth-step release gate rerun fingerprint should fail locally")
    require(
        bad_transition_sixth_step_release_gate_rerun_check[
            "artifact_evidence_package_transition_sixth_step_release_gate_rerun_check_requested"
        ]
        is True,
        bad_transition_sixth_step_release_gate_rerun_check,
    )
    require(
        bad_transition_sixth_step_release_gate_rerun_check[
            "evidence_package_transition_sixth_step_release_gate_rerun_fingerprint_supplied"
        ]
        is True,
        bad_transition_sixth_step_release_gate_rerun_check,
    )
    require(
        bad_transition_sixth_step_release_gate_rerun_check[
            "evidence_package_transition_sixth_step_release_gate_rerun_fingerprint_input"
        ]
        == "fnv1a64:0000000000000000",
        bad_transition_sixth_step_release_gate_rerun_check,
    )
    require(
        bad_transition_sixth_step_release_gate_rerun_check[
            "evidence_package_transition_sixth_step_release_gate_rerun_fingerprint_computed"
        ]
        == single_transition_sixth_step_release_gate_rerun_fingerprint,
        bad_transition_sixth_step_release_gate_rerun_check,
    )
    require(
        bad_transition_sixth_step_release_gate_rerun_check[
            "evidence_package_transition_sixth_step_release_gate_rerun_consistency_check_passed"
        ]
        is False,
        bad_transition_sixth_step_release_gate_rerun_check,
    )
    assert_closed_public_state(bad_transition_sixth_step_release_gate_rerun_check)

    code, bad_transition_seventh_step_release_gate_rerun_record_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "operator_approval_record",
        "--evidence-package-transition-seventh-step-release-gate-rerun-record-check",
        "--evidence-package-transition-seventh-step-release-gate-rerun-record-fingerprint",
        "fnv1a64:0000000000000000",
        "--json",
    ])
    require(code == 1, "mismatched transition seventh-step release gate rerun record fingerprint should fail locally")
    require(
        bad_transition_seventh_step_release_gate_rerun_record_check[
            "artifact_evidence_package_transition_seventh_step_release_gate_rerun_record_check_requested"
        ]
        is True,
        bad_transition_seventh_step_release_gate_rerun_record_check,
    )
    require(
        bad_transition_seventh_step_release_gate_rerun_record_check[
            "evidence_package_transition_seventh_step_release_gate_rerun_record_fingerprint_supplied"
        ]
        is True,
        bad_transition_seventh_step_release_gate_rerun_record_check,
    )
    require(
        bad_transition_seventh_step_release_gate_rerun_record_check[
            "evidence_package_transition_seventh_step_release_gate_rerun_record_fingerprint_input"
        ]
        == "fnv1a64:0000000000000000",
        bad_transition_seventh_step_release_gate_rerun_record_check,
    )
    require(
        bad_transition_seventh_step_release_gate_rerun_record_check[
            "evidence_package_transition_seventh_step_release_gate_rerun_record_fingerprint_computed"
        ]
        == single_transition_seventh_step_release_gate_rerun_record_fingerprint,
        bad_transition_seventh_step_release_gate_rerun_record_check,
    )
    require(
        bad_transition_seventh_step_release_gate_rerun_record_check[
            "evidence_package_transition_seventh_step_release_gate_rerun_record_consistency_check_passed"
        ]
        is False,
        bad_transition_seventh_step_release_gate_rerun_record_check,
    )
    assert_closed_public_state(bad_transition_seventh_step_release_gate_rerun_record_check)

    code, bad_release_readiness_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "operator_approval_record",
        "--evidence-package-release-readiness-check",
        "--evidence-package-release-readiness-fingerprint",
        "fnv1a64:0000000000000000",
        "--json",
    ])
    require(code == 1, "mismatched evidence package release readiness fingerprint should fail locally")
    require(
        bad_release_readiness_check["artifact_evidence_package_release_readiness_check_requested"]
        is True,
        bad_release_readiness_check,
    )
    require(
        bad_release_readiness_check["evidence_package_release_readiness_fingerprint_supplied"]
        is True,
        bad_release_readiness_check,
    )
    require(
        bad_release_readiness_check["evidence_package_release_readiness_fingerprint_input"]
        == "fnv1a64:0000000000000000",
        bad_release_readiness_check,
    )
    require(
        bad_release_readiness_check["evidence_package_release_readiness_fingerprint_computed"]
        == single_release_readiness_fingerprint,
        bad_release_readiness_check,
    )
    require(
        bad_release_readiness_check[
            "evidence_package_release_readiness_consistency_check_passed"
        ]
        is False,
        bad_release_readiness_check,
    )
    assert_closed_public_state(bad_release_readiness_check)

    code, missing_evidence_status_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--evidence-package-status-check",
        "--json",
    ])
    require(code == 1, "missing evidence package status fingerprint should fail locally")
    require(
        missing_evidence_status_check["artifact_evidence_package_status_check_requested"] is True,
        missing_evidence_status_check,
    )
    require(
        missing_evidence_status_check["evidence_package_status_fingerprint_supplied"] is False,
        missing_evidence_status_check,
    )
    require(
        missing_evidence_status_check["evidence_package_status_consistency_check_passed"] is False,
        missing_evidence_status_check,
    )
    assert_closed_public_state(missing_evidence_status_check)

    code, missing_transition_audit_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--evidence-package-transition-audit-check",
        "--json",
    ])
    require(code == 1, "missing transition audit fingerprint should fail locally")
    require(
        missing_transition_audit_check[
            "artifact_evidence_package_transition_audit_check_requested"
        ]
        is True,
        missing_transition_audit_check,
    )
    require(
        missing_transition_audit_check["evidence_package_transition_audit_fingerprint_supplied"]
        is False,
        missing_transition_audit_check,
    )
    require(
        missing_transition_audit_check[
            "evidence_package_transition_audit_consistency_check_passed"
        ]
        is False,
        missing_transition_audit_check,
    )
    assert_closed_public_state(missing_transition_audit_check)

    code, missing_transition_sequence_guard_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--evidence-package-transition-sequence-guard-check",
        "--json",
    ])
    require(code == 1, "missing transition sequence guard fingerprint should fail locally")
    require(
        missing_transition_sequence_guard_check[
            "artifact_evidence_package_transition_sequence_guard_check_requested"
        ]
        is True,
        missing_transition_sequence_guard_check,
    )
    require(
        missing_transition_sequence_guard_check[
            "evidence_package_transition_sequence_guard_fingerprint_supplied"
        ]
        is False,
        missing_transition_sequence_guard_check,
    )
    require(
        missing_transition_sequence_guard_check[
            "evidence_package_transition_sequence_guard_consistency_check_passed"
        ]
        is False,
        missing_transition_sequence_guard_check,
    )
    assert_closed_public_state(missing_transition_sequence_guard_check)

    code, missing_transition_first_step_handoff_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--evidence-package-transition-first-step-handoff-check",
        "--json",
    ])
    require(code == 1, "missing transition first-step handoff fingerprint should fail locally")
    require(
        missing_transition_first_step_handoff_check[
            "artifact_evidence_package_transition_first_step_handoff_check_requested"
        ]
        is True,
        missing_transition_first_step_handoff_check,
    )
    require(
        missing_transition_first_step_handoff_check[
            "evidence_package_transition_first_step_handoff_fingerprint_supplied"
        ]
        is False,
        missing_transition_first_step_handoff_check,
    )
    require(
        missing_transition_first_step_handoff_check[
            "evidence_package_transition_first_step_handoff_consistency_check_passed"
        ]
        is False,
        missing_transition_first_step_handoff_check,
    )
    assert_closed_public_state(missing_transition_first_step_handoff_check)

    code, missing_transition_second_step_truth_validation_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--evidence-package-transition-second-step-truth-validation-check",
        "--json",
    ])
    require(code == 1, "missing transition second-step truth-validation fingerprint should fail locally")
    require(
        missing_transition_second_step_truth_validation_check[
            "artifact_evidence_package_transition_second_step_truth_validation_check_requested"
        ]
        is True,
        missing_transition_second_step_truth_validation_check,
    )
    require(
        missing_transition_second_step_truth_validation_check[
            "evidence_package_transition_second_step_truth_validation_fingerprint_supplied"
        ]
        is False,
        missing_transition_second_step_truth_validation_check,
    )
    require(
        missing_transition_second_step_truth_validation_check[
            "evidence_package_transition_second_step_truth_validation_consistency_check_passed"
        ]
        is False,
        missing_transition_second_step_truth_validation_check,
    )
    assert_closed_public_state(missing_transition_second_step_truth_validation_check)

    code, missing_transition_third_step_acceptance_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--evidence-package-transition-third-step-acceptance-check",
        "--json",
    ])
    require(code == 1, "missing transition third-step acceptance fingerprint should fail locally")
    require(
        missing_transition_third_step_acceptance_check[
            "artifact_evidence_package_transition_third_step_acceptance_check_requested"
        ]
        is True,
        missing_transition_third_step_acceptance_check,
    )
    require(
        missing_transition_third_step_acceptance_check[
            "evidence_package_transition_third_step_acceptance_fingerprint_supplied"
        ]
        is False,
        missing_transition_third_step_acceptance_check,
    )
    require(
        missing_transition_third_step_acceptance_check[
            "evidence_package_transition_third_step_acceptance_consistency_check_passed"
        ]
        is False,
        missing_transition_third_step_acceptance_check,
    )
    assert_closed_public_state(missing_transition_third_step_acceptance_check)

    code, missing_transition_fourth_step_approval_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--evidence-package-transition-fourth-step-approval-check",
        "--json",
    ])
    require(code == 1, "missing transition fourth-step approval fingerprint should fail locally")
    require(
        missing_transition_fourth_step_approval_check[
            "artifact_evidence_package_transition_fourth_step_approval_check_requested"
        ]
        is True,
        missing_transition_fourth_step_approval_check,
    )
    require(
        missing_transition_fourth_step_approval_check[
            "evidence_package_transition_fourth_step_approval_fingerprint_supplied"
        ]
        is False,
        missing_transition_fourth_step_approval_check,
    )
    require(
        missing_transition_fourth_step_approval_check[
            "evidence_package_transition_fourth_step_approval_consistency_check_passed"
        ]
        is False,
        missing_transition_fourth_step_approval_check,
    )
    assert_closed_public_state(missing_transition_fourth_step_approval_check)

    code, missing_transition_fifth_step_persistence_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--evidence-package-transition-fifth-step-persistence-check",
        "--json",
    ])
    require(code == 1, "missing transition fifth-step persistence fingerprint should fail locally")
    require(
        missing_transition_fifth_step_persistence_check[
            "artifact_evidence_package_transition_fifth_step_persistence_check_requested"
        ]
        is True,
        missing_transition_fifth_step_persistence_check,
    )
    require(
        missing_transition_fifth_step_persistence_check[
            "evidence_package_transition_fifth_step_persistence_fingerprint_supplied"
        ]
        is False,
        missing_transition_fifth_step_persistence_check,
    )
    require(
        missing_transition_fifth_step_persistence_check[
            "evidence_package_transition_fifth_step_persistence_consistency_check_passed"
        ]
        is False,
        missing_transition_fifth_step_persistence_check,
    )
    assert_closed_public_state(missing_transition_fifth_step_persistence_check)

    code, missing_transition_sixth_step_release_gate_rerun_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--evidence-package-transition-sixth-step-release-gate-rerun-check",
        "--json",
    ])
    require(code == 1, "missing transition sixth-step release gate rerun fingerprint should fail locally")
    require(
        missing_transition_sixth_step_release_gate_rerun_check[
            "artifact_evidence_package_transition_sixth_step_release_gate_rerun_check_requested"
        ]
        is True,
        missing_transition_sixth_step_release_gate_rerun_check,
    )
    require(
        missing_transition_sixth_step_release_gate_rerun_check[
            "evidence_package_transition_sixth_step_release_gate_rerun_fingerprint_supplied"
        ]
        is False,
        missing_transition_sixth_step_release_gate_rerun_check,
    )
    require(
        missing_transition_sixth_step_release_gate_rerun_check[
            "evidence_package_transition_sixth_step_release_gate_rerun_consistency_check_passed"
        ]
        is False,
        missing_transition_sixth_step_release_gate_rerun_check,
    )
    assert_closed_public_state(missing_transition_sixth_step_release_gate_rerun_check)

    code, missing_transition_seventh_step_release_gate_rerun_record_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--evidence-package-transition-seventh-step-release-gate-rerun-record-check",
        "--json",
    ])
    require(code == 1, "missing transition seventh-step release gate rerun record fingerprint should fail locally")
    require(
        missing_transition_seventh_step_release_gate_rerun_record_check[
            "artifact_evidence_package_transition_seventh_step_release_gate_rerun_record_check_requested"
        ]
        is True,
        missing_transition_seventh_step_release_gate_rerun_record_check,
    )
    require(
        missing_transition_seventh_step_release_gate_rerun_record_check[
            "evidence_package_transition_seventh_step_release_gate_rerun_record_fingerprint_supplied"
        ]
        is False,
        missing_transition_seventh_step_release_gate_rerun_record_check,
    )
    require(
        missing_transition_seventh_step_release_gate_rerun_record_check[
            "evidence_package_transition_seventh_step_release_gate_rerun_record_consistency_check_passed"
        ]
        is False,
        missing_transition_seventh_step_release_gate_rerun_record_check,
    )
    assert_closed_public_state(missing_transition_seventh_step_release_gate_rerun_record_check)

    code, missing_release_readiness_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--evidence-package-release-readiness-check",
        "--json",
    ])
    require(code == 1, "missing evidence package release readiness fingerprint should fail locally")
    require(
        missing_release_readiness_check["artifact_evidence_package_release_readiness_check_requested"]
        is True,
        missing_release_readiness_check,
    )
    require(
        missing_release_readiness_check["evidence_package_release_readiness_fingerprint_supplied"]
        is False,
        missing_release_readiness_check,
    )
    require(
        missing_release_readiness_check[
            "evidence_package_release_readiness_consistency_check_passed"
        ]
        is False,
        missing_release_readiness_check,
    )
    assert_closed_public_state(missing_release_readiness_check)

    code, valid = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "manual_operator_command_record",
        "--receipt-hash",
        valid_hash,
        "--validate",
        "--json",
    ])
    require(code == 0, "known artifact with SHA-256-shaped hash should pass local shape validation")
    require(valid["requested_artifact_known"] is True, valid)
    require(valid["receipt_hash_shape_valid"] is True, valid)
    require(valid["local_validation_passed"] is True, valid)
    assert_closed_public_state(valid)

    code, invalid_hash = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "manual_operator_command_record",
        "--receipt-hash",
        "not-a-sha256",
        "--validate",
        "--json",
    ])
    require(code == 1, "invalid SHA-256 shape should fail")
    require(invalid_hash["requested_artifact_known"] is True, invalid_hash)
    require(invalid_hash["receipt_hash_shape_valid"] is False, invalid_hash)
    require(invalid_hash["local_validation_passed"] is False, invalid_hash)
    assert_closed_public_state(invalid_hash)

    code, unknown = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "unknown_record",
        "--receipt-hash",
        valid_hash,
        "--validate",
        "--json",
    ])
    require(code == 1, "unknown artifact should fail validation")
    require(unknown["requested_artifact_known"] is False, unknown)
    require(unknown["receipt_hash_shape_valid"] is True, unknown)
    require(unknown["local_validation_passed"] is False, unknown)
    assert_closed_public_state(unknown)

    artifact_bytes = (
        b'{"record_id":"manual-1","created_at":"2026-07-06T00:00:00Z",'
        b'"operator_id":"local-operator","command":"verify","target_surface":"public_openai",'
        b'"release_gate":"public_openai_non_streaming_200","receipt_hash":"pending"}\n'
    )
    artifact_sha256 = hashlib.sha256(artifact_bytes).hexdigest()
    mismatched_artifact_sha256 = "0" * 64
    if mismatched_artifact_sha256 == artifact_sha256:
        mismatched_artifact_sha256 = "1" * 64

    with tempfile.TemporaryDirectory() as temp_dir:
        artifact_path = Path(temp_dir) / "manual_operator_command_record.json"
        artifact_path.write_bytes(artifact_bytes)
        missing_artifact_path = Path(temp_dir) / "missing_manual_operator_command_record.json"

        code, content_bound_valid = run_json([
            str(cubulate),
            "public-200-receipt-artifact",
            "--artifact",
            "manual_operator_command_record",
            "--receipt-hash",
            artifact_sha256,
            "--artifact-content-file",
            str(artifact_path),
            "--validate",
            "--json",
        ])
        require(
            code == 0,
            "known artifact with matching content file sha256 should pass local validation",
        )
        require(content_bound_valid["requested_artifact_known"] is True, content_bound_valid)
        require(content_bound_valid["receipt_hash_shape_valid"] is True, content_bound_valid)
        require(content_bound_valid["local_validation_shape_only"] is False, content_bound_valid)
        require(content_bound_valid["local_validation_passed"] is True, content_bound_valid)
        require(content_bound_valid["artifact_content_file_supplied"] is True, content_bound_valid)
        require(
            content_bound_valid["artifact_content_file_path"] == str(artifact_path),
            content_bound_valid,
        )
        require(
            content_bound_valid["artifact_content_file_readable"] is True,
            content_bound_valid,
        )
        require(
            content_bound_valid["artifact_content_bytes_read"] == len(artifact_bytes),
            content_bound_valid,
        )
        require(
            content_bound_valid["artifact_content_sha256_computed"] == artifact_sha256,
            content_bound_valid,
        )
        require(
            content_bound_valid["artifact_content_sha256_matches_receipt_hash"] is True,
            content_bound_valid,
        )
        require(
            content_bound_valid["selected_artifact_content_present_locally"] is True,
            content_bound_valid,
        )
        assert_locally_prepared_progression(
            content_bound_valid,
            "manual_operator_command_record",
        )
        assert_closed_public_state(content_bound_valid)

        code, content_truth_validated = run_json([
            str(cubulate),
            "public-200-receipt-artifact",
            "--artifact",
            "manual_operator_command_record",
            "--receipt-hash",
            artifact_sha256,
            "--artifact-content-file",
            str(artifact_path),
            "--content-truth-validated",
            "--validate",
            "--json",
        ])
        require(
            code == 0,
            "truth-validated prepared artifact should pass local truth-validation progression",
        )
        require(content_truth_validated["local_validation_passed"] is True, content_truth_validated)
        assert_locally_truth_validated_progression(
            content_truth_validated,
            "manual_operator_command_record",
        )
        assert_closed_public_state(content_truth_validated)

        code, acceptance_recorded = run_json([
            str(cubulate),
            "public-200-receipt-artifact",
            "--artifact",
            "manual_operator_command_record",
            "--receipt-hash",
            artifact_sha256,
            "--artifact-content-file",
            str(artifact_path),
            "--content-truth-validated",
            "--acceptance-recorded",
            "--validate",
            "--release-gate-summary",
            "--evidence-package-status",
            "--evidence-package-transition-audit",
            "--evidence-package-transition-sequence-guard",
            "--evidence-package-transition-first-step-handoff",
            "--evidence-package-transition-second-step-truth-validation",
            "--evidence-package-transition-third-step-acceptance",
            "--evidence-package-transition-fourth-step-approval",
            "--evidence-package-transition-fifth-step-persistence",
            "--evidence-package-transition-sixth-step-release-gate-rerun",
            "--evidence-package-transition-seventh-step-release-gate-rerun-record",
            "--evidence-package-release-readiness",
            "--json",
        ])
        require(
            code == 0,
            "acceptance-recorded truth-validated artifact should pass local acceptance progression",
        )
        require(acceptance_recorded["local_validation_passed"] is True, acceptance_recorded)
        assert_locally_accepted_progression(
            acceptance_recorded,
            "manual_operator_command_record",
        )
        assert_closed_public_state(acceptance_recorded, expected_accepted=True)

        code, approval_recorded = run_json([
            str(cubulate),
            "public-200-receipt-artifact",
            "--artifact",
            "manual_operator_command_record",
            "--receipt-hash",
            artifact_sha256,
            "--artifact-content-file",
            str(artifact_path),
            "--content-truth-validated",
            "--acceptance-recorded",
            "--approval-recorded",
            "--validate",
            "--json",
        ])
        require(
            code == 0,
            "approval-recorded accepted artifact should pass local approval progression",
        )
        require(approval_recorded["local_validation_passed"] is True, approval_recorded)
        assert_locally_approved_progression(
            approval_recorded,
            "manual_operator_command_record",
        )
        assert_closed_public_state(
            approval_recorded,
            expected_accepted=True,
            expected_approved=True,
        )

        code, package_persisted = run_json([
            str(cubulate),
            "public-200-receipt-artifact",
            "--artifact",
            "manual_operator_command_record",
            "--receipt-hash",
            artifact_sha256,
            "--artifact-content-file",
            str(artifact_path),
            "--content-truth-validated",
            "--acceptance-recorded",
            "--approval-recorded",
            "--package-persisted",
            "--validate",
            "--json",
        ])
        require(
            code == 0,
            "package-persisted approved artifact should pass local persistence progression",
        )
        require(package_persisted["local_validation_passed"] is True, package_persisted)
        assert_locally_persisted_progression(
            package_persisted,
            "manual_operator_command_record",
        )
        assert_closed_public_state(
            package_persisted,
            expected_accepted=True,
            expected_approved=True,
            expected_persisted=True,
        )

        code, release_gate_rerun_completed = run_json([
            str(cubulate),
            "public-200-receipt-artifact",
            "--artifact",
            "manual_operator_command_record",
            "--receipt-hash",
            artifact_sha256,
            "--artifact-content-file",
            str(artifact_path),
            "--content-truth-validated",
            "--acceptance-recorded",
            "--approval-recorded",
            "--package-persisted",
            "--release-gate-rerun-completed",
            "--validate",
            "--json",
        ])
        require(
            code == 0,
            "release-gate-rerun-completed persisted artifact should pass local sixth-step progression",
        )
        require(
            release_gate_rerun_completed["local_validation_passed"] is True,
            release_gate_rerun_completed,
        )
        assert_locally_release_gate_rerun_completed_progression(
            release_gate_rerun_completed,
            "manual_operator_command_record",
        )
        assert_closed_public_state(
            release_gate_rerun_completed,
            expected_accepted=True,
            expected_approved=True,
            expected_persisted=True,
            expected_release_gate_rerun_completed=True,
        )

        code, release_gate_rerun_recorded = run_json([
            str(cubulate),
            "public-200-receipt-artifact",
            "--artifact",
            "manual_operator_command_record",
            "--receipt-hash",
            artifact_sha256,
            "--artifact-content-file",
            str(artifact_path),
            "--content-truth-validated",
            "--acceptance-recorded",
            "--approval-recorded",
            "--package-persisted",
            "--release-gate-rerun-completed",
            "--release-gate-rerun-recorded",
            "--validate",
            "--json",
        ])
        require(
            code == 0,
            "release-gate-rerun-recorded rerun-completed artifact should pass local seventh-step progression",
        )
        require(
            release_gate_rerun_recorded["local_validation_passed"] is True,
            release_gate_rerun_recorded,
        )
        assert_locally_release_gate_rerun_recorded_progression(
            release_gate_rerun_recorded,
            "manual_operator_command_record",
        )
        assert_closed_public_state(
            release_gate_rerun_recorded,
            expected_accepted=True,
            expected_approved=True,
            expected_persisted=True,
            expected_release_gate_rerun_completed=True,
            expected_release_gate_rerun_recorded=True,
        )

        code, content_bound_mismatch = run_json([
            str(cubulate),
            "public-200-receipt-artifact",
            "--artifact",
            "manual_operator_command_record",
            "--receipt-hash",
            mismatched_artifact_sha256,
            "--artifact-content-file",
            str(artifact_path),
            "--validate",
            "--json",
        ])
        require(code == 1, "mismatched content file sha256 should fail local validation")
        require(
            content_bound_mismatch["requested_artifact_known"] is True,
            content_bound_mismatch,
        )
        require(
            content_bound_mismatch["receipt_hash_shape_valid"] is True,
            content_bound_mismatch,
        )
        require(
            content_bound_mismatch["local_validation_shape_only"] is False,
            content_bound_mismatch,
        )
        require(
            content_bound_mismatch["artifact_content_file_readable"] is True,
            content_bound_mismatch,
        )
        require(
            content_bound_mismatch["artifact_content_sha256_computed"] == artifact_sha256,
            content_bound_mismatch,
        )
        require(
            content_bound_mismatch["artifact_content_sha256_matches_receipt_hash"] is False,
            content_bound_mismatch,
        )
        require(
            content_bound_mismatch["local_validation_passed"] is False,
            content_bound_mismatch,
        )
        assert_closed_public_state(content_bound_mismatch)

        code, invalid_truth_validation_claim = run_json([
            str(cubulate),
            "public-200-receipt-artifact",
            "--artifact",
            "manual_operator_command_record",
            "--receipt-hash",
            mismatched_artifact_sha256,
            "--artifact-content-file",
            str(artifact_path),
            "--content-truth-validated",
            "--json",
        ])
        require(
            code == 1,
            "truth-validation claim with mismatched content file sha256 should fail",
        )
        require(
            invalid_truth_validation_claim["content_truth_validation_claimed"] is True,
            invalid_truth_validation_claim,
        )
        require(
            invalid_truth_validation_claim["selected_artifact_content_truth_validated_locally"]
            is False,
            invalid_truth_validation_claim,
        )
        require(
            invalid_truth_validation_claim["artifact_content_sha256_matches_receipt_hash"]
            is False,
            invalid_truth_validation_claim,
        )
        assert_closed_public_state(invalid_truth_validation_claim)

        code, invalid_acceptance_claim = run_json([
            str(cubulate),
            "public-200-receipt-artifact",
            "--artifact",
            "manual_operator_command_record",
            "--receipt-hash",
            artifact_sha256,
            "--artifact-content-file",
            str(artifact_path),
            "--acceptance-recorded",
            "--json",
        ])
        require(
            code == 1,
            "acceptance-recorded claim without truth-validation progression should fail",
        )
        require(
            invalid_acceptance_claim["acceptance_recorded_claimed"] is True,
            invalid_acceptance_claim,
        )
        require(
            invalid_acceptance_claim["artifact_content_sha256_matches_receipt_hash"] is True,
            invalid_acceptance_claim,
        )
        require(
            invalid_acceptance_claim["selected_artifact_content_truth_validated_locally"]
            is False,
            invalid_acceptance_claim,
        )
        require(
            invalid_acceptance_claim["selected_artifact_acceptance_recorded_locally"]
            is False,
            invalid_acceptance_claim,
        )
        require(invalid_acceptance_claim["accepted"] is False, invalid_acceptance_claim)
        assert_closed_public_state(invalid_acceptance_claim)

        code, invalid_approval_claim = run_json([
            str(cubulate),
            "public-200-receipt-artifact",
            "--artifact",
            "manual_operator_command_record",
            "--receipt-hash",
            artifact_sha256,
            "--artifact-content-file",
            str(artifact_path),
            "--content-truth-validated",
            "--approval-recorded",
            "--validate",
            "--json",
        ])
        require(
            code == 1,
            "approval-recorded claim without acceptance progression should fail",
        )
        require(
            invalid_approval_claim["content_truth_validation_claimed"] is True,
            invalid_approval_claim,
        )
        require(
            invalid_approval_claim["approval_recorded_claimed"] is True,
            invalid_approval_claim,
        )
        require(
            invalid_approval_claim["selected_artifact_content_truth_validated_locally"]
            is True,
            invalid_approval_claim,
        )
        require(
            invalid_approval_claim["selected_artifact_acceptance_recorded_locally"]
            is False,
            invalid_approval_claim,
        )
        require(
            invalid_approval_claim["selected_artifact_approval_recorded_locally"]
            is False,
            invalid_approval_claim,
        )
        require(invalid_approval_claim["accepted"] is False, invalid_approval_claim)
        require(invalid_approval_claim["approved"] is False, invalid_approval_claim)
        assert_closed_public_state(invalid_approval_claim)

        code, invalid_persistence_claim = run_json([
            str(cubulate),
            "public-200-receipt-artifact",
            "--artifact",
            "manual_operator_command_record",
            "--receipt-hash",
            artifact_sha256,
            "--artifact-content-file",
            str(artifact_path),
            "--content-truth-validated",
            "--acceptance-recorded",
            "--package-persisted",
            "--validate",
            "--json",
        ])
        require(
            code == 1,
            "package-persisted claim without approval progression should fail",
        )
        require(
            invalid_persistence_claim["local_validation_passed"] is True,
            invalid_persistence_claim,
        )
        require(
            invalid_persistence_claim["content_truth_validation_claimed"] is True,
            invalid_persistence_claim,
        )
        require(
            invalid_persistence_claim["acceptance_recorded_claimed"] is True,
            invalid_persistence_claim,
        )
        require(
            invalid_persistence_claim["package_persisted_claimed"] is True,
            invalid_persistence_claim,
        )
        require(
            invalid_persistence_claim["selected_artifact_content_truth_validated_locally"]
            is True,
            invalid_persistence_claim,
        )
        require(
            invalid_persistence_claim["selected_artifact_acceptance_recorded_locally"]
            is True,
            invalid_persistence_claim,
        )
        require(
            invalid_persistence_claim["selected_artifact_approval_recorded_locally"]
            is False,
            invalid_persistence_claim,
        )
        require(
            invalid_persistence_claim["selected_artifact_package_persisted_locally"]
            is False,
            invalid_persistence_claim,
        )
        require(
            invalid_persistence_claim["accepted"] is True,
            invalid_persistence_claim,
        )
        require(
            invalid_persistence_claim["approved"] is False,
            invalid_persistence_claim,
        )
        assert_closed_public_state(
            invalid_persistence_claim,
            expected_accepted=True,
        )

        code, invalid_release_gate_rerun_completed_claim = run_json([
            str(cubulate),
            "public-200-receipt-artifact",
            "--artifact",
            "manual_operator_command_record",
            "--receipt-hash",
            artifact_sha256,
            "--artifact-content-file",
            str(artifact_path),
            "--content-truth-validated",
            "--acceptance-recorded",
            "--approval-recorded",
            "--release-gate-rerun-completed",
            "--validate",
            "--json",
        ])
        require(
            code == 1,
            "release-gate-rerun-completed claim without persistence progression should fail",
        )
        require(
            invalid_release_gate_rerun_completed_claim["local_validation_passed"] is True,
            invalid_release_gate_rerun_completed_claim,
        )
        require(
            invalid_release_gate_rerun_completed_claim["release_gate_rerun_completed_claimed"]
            is True,
            invalid_release_gate_rerun_completed_claim,
        )
        require(
            invalid_release_gate_rerun_completed_claim[
                "selected_artifact_content_truth_validated_locally"
            ]
            is True,
            invalid_release_gate_rerun_completed_claim,
        )
        require(
            invalid_release_gate_rerun_completed_claim[
                "selected_artifact_acceptance_recorded_locally"
            ]
            is True,
            invalid_release_gate_rerun_completed_claim,
        )
        require(
            invalid_release_gate_rerun_completed_claim[
                "selected_artifact_approval_recorded_locally"
            ]
            is True,
            invalid_release_gate_rerun_completed_claim,
        )
        require(
            invalid_release_gate_rerun_completed_claim[
                "selected_artifact_package_persisted_locally"
            ]
            is False,
            invalid_release_gate_rerun_completed_claim,
        )
        require(
            invalid_release_gate_rerun_completed_claim[
                "selected_artifact_release_gate_rerun_completed_locally"
            ]
            is False,
            invalid_release_gate_rerun_completed_claim,
        )
        require(
            invalid_release_gate_rerun_completed_claim["release_gate_rerun_completed"]
            is False,
            invalid_release_gate_rerun_completed_claim,
        )
        assert_closed_public_state(
            invalid_release_gate_rerun_completed_claim,
            expected_accepted=True,
            expected_approved=True,
        )

        code, invalid_release_gate_rerun_recorded_claim = run_json([
            str(cubulate),
            "public-200-receipt-artifact",
            "--artifact",
            "manual_operator_command_record",
            "--receipt-hash",
            artifact_sha256,
            "--artifact-content-file",
            str(artifact_path),
            "--content-truth-validated",
            "--acceptance-recorded",
            "--approval-recorded",
            "--package-persisted",
            "--release-gate-rerun-recorded",
            "--validate",
            "--json",
        ])
        require(
            code == 1,
            "release-gate-rerun-recorded claim without rerun-completed progression should fail",
        )
        require(
            invalid_release_gate_rerun_recorded_claim["local_validation_passed"] is True,
            invalid_release_gate_rerun_recorded_claim,
        )
        require(
            invalid_release_gate_rerun_recorded_claim["release_gate_rerun_recorded_claimed"]
            is True,
            invalid_release_gate_rerun_recorded_claim,
        )
        require(
            invalid_release_gate_rerun_recorded_claim[
                "selected_artifact_release_gate_rerun_completed_locally"
            ]
            is False,
            invalid_release_gate_rerun_recorded_claim,
        )
        require(
            invalid_release_gate_rerun_recorded_claim[
                "selected_artifact_release_gate_rerun_recorded_locally"
            ]
            is False,
            invalid_release_gate_rerun_recorded_claim,
        )
        require(
            invalid_release_gate_rerun_recorded_claim["release_gate_rerun_recorded"]
            is False,
            invalid_release_gate_rerun_recorded_claim,
        )
        assert_closed_public_state(
            invalid_release_gate_rerun_recorded_claim,
            expected_accepted=True,
            expected_approved=True,
            expected_persisted=True,
        )

        code, missing_content_file = run_json([
            str(cubulate),
            "public-200-receipt-artifact",
            "--artifact",
            "manual_operator_command_record",
            "--receipt-hash",
            artifact_sha256,
            "--artifact-content-file",
            str(missing_artifact_path),
            "--validate",
            "--json",
        ])
        require(code == 1, "missing content file should fail local validation")
        require(
            missing_content_file["artifact_content_file_supplied"] is True,
            missing_content_file,
        )
        require(
            missing_content_file["artifact_content_file_path"] == str(missing_artifact_path),
            missing_content_file,
        )
        require(
            missing_content_file["artifact_content_file_readable"] is False,
            missing_content_file,
        )
        require(
            missing_content_file["artifact_content_bytes_read"] == 0,
            missing_content_file,
        )
        require(
            missing_content_file["artifact_content_sha256_computed"] is None,
            missing_content_file,
        )
        require(
            missing_content_file["artifact_content_sha256_matches_receipt_hash"] is False,
            missing_content_file,
        )
        require(
            missing_content_file["selected_artifact_content_present_locally"] is False,
            missing_content_file,
        )
        require(
            missing_content_file["local_validation_passed"] is False,
            missing_content_file,
        )
        assert_closed_public_state(missing_content_file)

        text_content_bound_valid = run([
            str(cubulate),
            "public-200-receipt-artifact",
            "--artifact",
            "manual_operator_command_record",
            "--receipt-hash",
            artifact_sha256,
            "--artifact-content-file",
            str(artifact_path),
            "--validate",
        ])
        require(
            text_content_bound_valid.returncode == 0,
            "text content-bound validation should pass",
        )
        require(
            "local_validation_shape_only: false" in text_content_bound_valid.stdout,
            text_content_bound_valid.stdout,
        )
        require(
            "artifact_content_file_supplied: true" in text_content_bound_valid.stdout,
            text_content_bound_valid.stdout,
        )
        require(
            f"artifact_content_file_path: {artifact_path}" in text_content_bound_valid.stdout,
            text_content_bound_valid.stdout,
        )
        require(
            "artifact_content_file_readable: true" in text_content_bound_valid.stdout,
            text_content_bound_valid.stdout,
        )
        require(
            f"artifact_content_bytes_read: {len(artifact_bytes)}"
            in text_content_bound_valid.stdout,
            text_content_bound_valid.stdout,
        )
        require(
            f"artifact_content_sha256_computed: {artifact_sha256}"
            in text_content_bound_valid.stdout,
            text_content_bound_valid.stdout,
        )
        require(
            "artifact_content_sha256_matches_receipt_hash: true"
            in text_content_bound_valid.stdout,
            text_content_bound_valid.stdout,
        )
        require(
            "selected_artifact_content_present_locally: true"
            in text_content_bound_valid.stdout,
            text_content_bound_valid.stdout,
        )
        require(
            "release_allowed: false" in text_content_bound_valid.stdout,
            text_content_bound_valid.stdout,
        )

        text_prepared_progression = run([
            str(cubulate),
            "public-200-receipt-artifact",
            "--artifact",
            "manual_operator_command_record",
            "--receipt-hash",
            artifact_sha256,
            "--artifact-content-file",
            str(artifact_path),
            "--evidence-package-status",
            "--evidence-package-transition-audit",
            "--evidence-package-transition-sequence-guard",
            "--evidence-package-transition-first-step-handoff",
            "--evidence-package-transition-second-step-truth-validation",
            "--evidence-package-transition-third-step-acceptance",
            "--evidence-package-transition-fourth-step-approval",
            "--evidence-package-transition-fifth-step-persistence",
            "--evidence-package-transition-sixth-step-release-gate-rerun",
            "--evidence-package-transition-seventh-step-release-gate-rerun-record",
            "--evidence-package-release-readiness",
        ])
        require(
            text_prepared_progression.returncode == 0,
            "text prepared progression surfaces should pass",
        )
        require(
            "receipt_artifact_evidence_package_status: blocked_truth_validation_not_completed"
            in text_prepared_progression.stdout,
            text_prepared_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_missing_count: 0"
            in text_prepared_progression.stdout,
            text_prepared_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_transition_audit_state: completed"
            in text_prepared_progression.stdout,
            text_prepared_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_transition_completed_count: 1"
            in text_prepared_progression.stdout,
            text_prepared_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_transition_sequence_guard_first_blocking_step: "
            "perform_content_truth_validation_offline"
            in text_prepared_progression.stdout,
            text_prepared_progression.stdout,
        )
        require(
            "artifact_evidence_package_transition_sequence_step[1]: "
            "prepare_artifact_content_and_receipt_hashes_offline completed"
            in text_prepared_progression.stdout,
            text_prepared_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_transition_first_step_handoff_state: completed"
            in text_prepared_progression.stdout,
            text_prepared_progression.stdout,
        )
        require(
            "artifact_evidence_package_transition_first_step_handoff_item[1]: "
            "artifact_type_named present"
            in text_prepared_progression.stdout,
            text_prepared_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_transition_second_step_truth_validation_present_item_count: 3"
            in text_prepared_progression.stdout,
            text_prepared_progression.stdout,
        )
        require(
            "artifact_evidence_package_transition_second_step_truth_validation_item[1]: "
            "first_step_handoff_complete_marker present"
            in text_prepared_progression.stdout,
            text_prepared_progression.stdout,
        )
        require(
            "artifact_evidence_package_transition_second_step_truth_validation[1]: "
            "manual_operator_command_record truth_validation_ready=false "
            "first_step_handoff_complete=true"
            in text_prepared_progression.stdout,
            text_prepared_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_transition_third_step_acceptance_artifact_content_present: true"
            in text_prepared_progression.stdout,
            text_prepared_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_transition_third_step_acceptance_receipt_hash_present: true"
            in text_prepared_progression.stdout,
            text_prepared_progression.stdout,
        )
        require(
            "artifact_evidence_package_transition_third_step_acceptance[1]: "
            "manual_operator_command_record acceptance_ready=false "
            "artifact_content_present=true receipt_hash_present=true"
            in text_prepared_progression.stdout,
            text_prepared_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_transition_fourth_step_approval_artifact_content_present: true"
            in text_prepared_progression.stdout,
            text_prepared_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_transition_fourth_step_approval_receipt_hash_present: true"
            in text_prepared_progression.stdout,
            text_prepared_progression.stdout,
        )
        require(
            "artifact_evidence_package_transition_fourth_step_approval[1]: "
            "manual_operator_command_record approval_ready=false "
            "artifact_content_present=true receipt_hash_present=true"
            in text_prepared_progression.stdout,
            text_prepared_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_transition_fifth_step_persistence_artifact_content_present: true"
            in text_prepared_progression.stdout,
            text_prepared_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_transition_fifth_step_persistence_receipt_hash_present: true"
            in text_prepared_progression.stdout,
            text_prepared_progression.stdout,
        )
        require(
            "artifact_evidence_package_transition_fifth_step_persistence[1]: "
            "manual_operator_command_record persistence_ready=false "
            "artifact_content_present=true receipt_hash_present=true"
            in text_prepared_progression.stdout,
            text_prepared_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_transition_sixth_step_release_gate_rerun_artifact_content_present: true"
            in text_prepared_progression.stdout,
            text_prepared_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_transition_sixth_step_release_gate_rerun_receipt_hash_present: true"
            in text_prepared_progression.stdout,
            text_prepared_progression.stdout,
        )
        require(
            "artifact_evidence_package_transition_sixth_step_release_gate_rerun[1]: "
            "manual_operator_command_record release_gate_rerun_ready=false "
            "artifact_content_present=true receipt_hash_present=true"
            in text_prepared_progression.stdout,
            text_prepared_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_transition_seventh_step_release_gate_rerun_record_artifact_content_present: true"
            in text_prepared_progression.stdout,
            text_prepared_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_transition_seventh_step_release_gate_rerun_record_receipt_hash_present: true"
            in text_prepared_progression.stdout,
            text_prepared_progression.stdout,
        )
        require(
            "artifact_evidence_package_transition_seventh_step_release_gate_rerun_record[1]: "
            "manual_operator_command_record release_gate_rerun_record_ready=false "
            "artifact_content_present=true receipt_hash_present=true"
            in text_prepared_progression.stdout,
            text_prepared_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_release_readiness_artifact_content_present: true"
            in text_prepared_progression.stdout,
            text_prepared_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_release_readiness_receipt_hash_present: true"
            in text_prepared_progression.stdout,
            text_prepared_progression.stdout,
        )
        require(
            "artifact_evidence_package_release_readiness[1]: "
            "manual_operator_command_record release_blocking "
            "artifact_content_present=true receipt_hash_present=true"
            in text_prepared_progression.stdout,
            text_prepared_progression.stdout,
        )

        text_truth_validated_progression = run([
            str(cubulate),
            "public-200-receipt-artifact",
            "--artifact",
            "manual_operator_command_record",
            "--receipt-hash",
            artifact_sha256,
            "--artifact-content-file",
            str(artifact_path),
            "--content-truth-validated",
            "--validate",
            "--release-gate-summary",
            "--evidence-package-status",
            "--evidence-package-transition-audit",
            "--evidence-package-transition-sequence-guard",
            "--evidence-package-transition-second-step-truth-validation",
            "--evidence-package-transition-third-step-acceptance",
            "--evidence-package-transition-fourth-step-approval",
            "--evidence-package-transition-fifth-step-persistence",
            "--evidence-package-transition-sixth-step-release-gate-rerun",
            "--evidence-package-transition-seventh-step-release-gate-rerun-record",
            "--evidence-package-release-readiness",
        ])
        require(
            text_truth_validated_progression.returncode == 0,
            "text truth-validated progression surfaces should pass",
        )
        require(
            "content_truth_validation_claimed: true"
            in text_truth_validated_progression.stdout,
            text_truth_validated_progression.stdout,
        )
        require(
            "selected_artifact_content_truth_validated_locally: true"
            in text_truth_validated_progression.stdout,
            text_truth_validated_progression.stdout,
        )
        require(
            "artifact_release_gate_blocker[1]: "
            "manual_operator_command_record truth_validated_waiting_acceptance"
            in text_truth_validated_progression.stdout,
            text_truth_validated_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_status: blocked_acceptance_not_completed"
            in text_truth_validated_progression.stdout,
            text_truth_validated_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_transition_sequence_guard_completed_step_count: 2"
            in text_truth_validated_progression.stdout,
            text_truth_validated_progression.stdout,
        )
        require(
            "artifact_evidence_package_transition_sequence_step[2]: "
            "perform_content_truth_validation_offline completed"
            in text_truth_validated_progression.stdout,
            text_truth_validated_progression.stdout,
        )
        require(
            "artifact_evidence_package_transition_sequence_step[3]: "
            "record_operator_acceptance_offline blocked"
            in text_truth_validated_progression.stdout,
            text_truth_validated_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_transition_second_step_truth_validation_state: completed"
            in text_truth_validated_progression.stdout,
            text_truth_validated_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_transition_second_step_truth_validation_present_item_count: 6"
            in text_truth_validated_progression.stdout,
            text_truth_validated_progression.stdout,
        )
        require(
            "artifact_evidence_package_transition_second_step_truth_validation[1]: "
            "manual_operator_command_record truth_validation_ready=true "
            "first_step_handoff_complete=true content_truth_validated=true"
            in text_truth_validated_progression.stdout,
            text_truth_validated_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_transition_third_step_acceptance_present_item_count: 2"
            in text_truth_validated_progression.stdout,
            text_truth_validated_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_transition_third_step_acceptance_content_truth_validated: true"
            in text_truth_validated_progression.stdout,
            text_truth_validated_progression.stdout,
        )
        require(
            "artifact_evidence_package_transition_third_step_acceptance[1]: "
            "manual_operator_command_record acceptance_ready=false "
            "artifact_content_present=true receipt_hash_present=true "
            "content_truth_validated=true"
            in text_truth_validated_progression.stdout,
            text_truth_validated_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_transition_fourth_step_approval_content_truth_validated: true"
            in text_truth_validated_progression.stdout,
            text_truth_validated_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_transition_fifth_step_persistence_content_truth_validated: true"
            in text_truth_validated_progression.stdout,
            text_truth_validated_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_transition_sixth_step_release_gate_rerun_content_truth_validated: true"
            in text_truth_validated_progression.stdout,
            text_truth_validated_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_transition_seventh_step_release_gate_rerun_record_content_truth_validated: true"
            in text_truth_validated_progression.stdout,
            text_truth_validated_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_release_readiness_content_truth_validated: true"
            in text_truth_validated_progression.stdout,
            text_truth_validated_progression.stdout,
        )
        require(
            "artifact_evidence_package_release_readiness[1]: "
            "manual_operator_command_record release_blocking "
            "artifact_content_present=true receipt_hash_present=true "
            "content_truth_validated=true"
            in text_truth_validated_progression.stdout,
            text_truth_validated_progression.stdout,
        )

        text_accepted_progression = run([
            str(cubulate),
            "public-200-receipt-artifact",
            "--artifact",
            "manual_operator_command_record",
            "--receipt-hash",
            artifact_sha256,
            "--artifact-content-file",
            str(artifact_path),
            "--content-truth-validated",
            "--acceptance-recorded",
            "--validate",
            "--release-gate-summary",
            "--evidence-package-status",
            "--evidence-package-transition-audit",
            "--evidence-package-transition-sequence-guard",
            "--evidence-package-transition-second-step-truth-validation",
            "--evidence-package-transition-third-step-acceptance",
            "--evidence-package-transition-fourth-step-approval",
            "--evidence-package-transition-fifth-step-persistence",
            "--evidence-package-transition-sixth-step-release-gate-rerun",
            "--evidence-package-transition-seventh-step-release-gate-rerun-record",
            "--evidence-package-release-readiness",
        ])
        require(
            text_accepted_progression.returncode == 0,
            "text acceptance-recorded progression surfaces should pass",
        )
        require(
            "acceptance_recorded_claimed: true" in text_accepted_progression.stdout,
            text_accepted_progression.stdout,
        )
        require(
            "selected_artifact_acceptance_recorded_locally: true"
            in text_accepted_progression.stdout,
            text_accepted_progression.stdout,
        )
        require("accepted: true" in text_accepted_progression.stdout, text_accepted_progression.stdout)
        require(
            "artifact_release_gate_blocker[1]: "
            "manual_operator_command_record accepted_waiting_approval"
            in text_accepted_progression.stdout,
            text_accepted_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_status: blocked_approval_not_completed"
            in text_accepted_progression.stdout,
            text_accepted_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_transition_sequence_guard_completed_step_count: 3"
            in text_accepted_progression.stdout,
            text_accepted_progression.stdout,
        )
        require(
            "artifact_evidence_package_transition_sequence_step[3]: "
            "record_operator_acceptance_offline completed"
            in text_accepted_progression.stdout,
            text_accepted_progression.stdout,
        )
        require(
            "artifact_evidence_package_transition_sequence_step[4]: "
            "record_operator_approval_offline blocked"
            in text_accepted_progression.stdout,
            text_accepted_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_transition_third_step_acceptance_state: completed"
            in text_accepted_progression.stdout,
            text_accepted_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_transition_third_step_acceptance_present_item_count: 6"
            in text_accepted_progression.stdout,
            text_accepted_progression.stdout,
        )
        require(
            "artifact_evidence_package_transition_third_step_acceptance[1]: "
            "manual_operator_command_record acceptance_ready=true "
            "artifact_content_present=true receipt_hash_present=true "
            "content_truth_validated=true"
            in text_accepted_progression.stdout,
            text_accepted_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_transition_fourth_step_approval_present_item_count: 2"
            in text_accepted_progression.stdout,
            text_accepted_progression.stdout,
        )
        require(
            "artifact_evidence_package_transition_fourth_step_approval[1]: "
            "manual_operator_command_record approval_ready=false "
            "artifact_content_present=true receipt_hash_present=true "
            "content_truth_validated=true acceptance_recorded=true"
            in text_accepted_progression.stdout,
            text_accepted_progression.stdout,
        )
        require(
            "artifact_evidence_package_transition_fifth_step_persistence[1]: "
            "manual_operator_command_record persistence_ready=false "
            "artifact_content_present=true receipt_hash_present=true "
            "content_truth_validated=true acceptance_recorded=true"
            in text_accepted_progression.stdout,
            text_accepted_progression.stdout,
        )
        require(
            "artifact_evidence_package_transition_sixth_step_release_gate_rerun[1]: "
            "manual_operator_command_record release_gate_rerun_ready=false "
            "artifact_content_present=true receipt_hash_present=true "
            "content_truth_validated=true acceptance_recorded=true"
            in text_accepted_progression.stdout,
            text_accepted_progression.stdout,
        )
        require(
            "artifact_evidence_package_transition_seventh_step_release_gate_rerun_record[1]: "
            "manual_operator_command_record release_gate_rerun_record_ready=false "
            "artifact_content_present=true receipt_hash_present=true "
            "content_truth_validated=true acceptance_recorded=true"
            in text_accepted_progression.stdout,
            text_accepted_progression.stdout,
        )
        require(
            "artifact_evidence_package_release_readiness[1]: "
            "manual_operator_command_record release_blocking "
            "artifact_content_present=true receipt_hash_present=true "
            "content_truth_validated=true acceptance_recorded=true"
            in text_accepted_progression.stdout,
            text_accepted_progression.stdout,
        )
        require("receipt_intake_enabled: false" in text_accepted_progression.stdout, text_accepted_progression.stdout)
        require("release_allowed: false" in text_accepted_progression.stdout, text_accepted_progression.stdout)
        require("public_200_ok: false" in text_accepted_progression.stdout, text_accepted_progression.stdout)

        text_approved_progression = run([
            str(cubulate),
            "public-200-receipt-artifact",
            "--artifact",
            "manual_operator_command_record",
            "--receipt-hash",
            artifact_sha256,
            "--artifact-content-file",
            str(artifact_path),
            "--content-truth-validated",
            "--acceptance-recorded",
            "--approval-recorded",
            "--validate",
            "--release-gate-summary",
            "--evidence-package-status",
            "--evidence-package-transition-audit",
            "--evidence-package-transition-sequence-guard",
            "--evidence-package-transition-second-step-truth-validation",
            "--evidence-package-transition-third-step-acceptance",
            "--evidence-package-transition-fourth-step-approval",
            "--evidence-package-transition-fifth-step-persistence",
            "--evidence-package-transition-sixth-step-release-gate-rerun",
            "--evidence-package-transition-seventh-step-release-gate-rerun-record",
            "--evidence-package-release-readiness",
        ])
        require(
            text_approved_progression.returncode == 0,
            "text approval-recorded progression surfaces should pass",
        )
        require(
            "approval_recorded_claimed: true" in text_approved_progression.stdout,
            text_approved_progression.stdout,
        )
        require(
            "selected_artifact_approval_recorded_locally: true"
            in text_approved_progression.stdout,
            text_approved_progression.stdout,
        )
        require("approved: true" in text_approved_progression.stdout, text_approved_progression.stdout)
        require(
            "artifact_release_gate_blocker[1]: "
            "manual_operator_command_record approved_waiting_persistence"
            in text_approved_progression.stdout,
            text_approved_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_status: blocked_persistence_not_completed"
            in text_approved_progression.stdout,
            text_approved_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_transition_sequence_guard_completed_step_count: 4"
            in text_approved_progression.stdout,
            text_approved_progression.stdout,
        )
        require(
            "artifact_evidence_package_transition_sequence_step[4]: "
            "record_operator_approval_offline completed"
            in text_approved_progression.stdout,
            text_approved_progression.stdout,
        )
        require(
            "artifact_evidence_package_transition_sequence_step[5]: "
            "persist_approved_receipt_package_offline blocked"
            in text_approved_progression.stdout,
            text_approved_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_transition_fourth_step_approval_state: completed"
            in text_approved_progression.stdout,
            text_approved_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_transition_fourth_step_approval_present_item_count: 6"
            in text_approved_progression.stdout,
            text_approved_progression.stdout,
        )
        require(
            "artifact_evidence_package_transition_fourth_step_approval[1]: "
            "manual_operator_command_record approval_ready=true "
            "artifact_content_present=true receipt_hash_present=true "
            "content_truth_validated=true acceptance_recorded=true approval_recorded=true"
            in text_approved_progression.stdout,
            text_approved_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_transition_fifth_step_persistence_present_item_count: 2"
            in text_approved_progression.stdout,
            text_approved_progression.stdout,
        )
        require(
            "artifact_evidence_package_transition_fifth_step_persistence_item[1]: "
            "fourth_step_approval_complete_marker present"
            in text_approved_progression.stdout,
            text_approved_progression.stdout,
        )
        require(
            "artifact_evidence_package_transition_fifth_step_persistence[1]: "
            "manual_operator_command_record persistence_ready=false "
            "artifact_content_present=true receipt_hash_present=true "
            "content_truth_validated=true acceptance_recorded=true approval_recorded=true"
            in text_approved_progression.stdout,
            text_approved_progression.stdout,
        )
        require(
            "artifact_evidence_package_transition_sixth_step_release_gate_rerun[1]: "
            "manual_operator_command_record release_gate_rerun_ready=false "
            "artifact_content_present=true receipt_hash_present=true "
            "content_truth_validated=true acceptance_recorded=true approval_recorded=true"
            in text_approved_progression.stdout,
            text_approved_progression.stdout,
        )
        require(
            "artifact_evidence_package_transition_seventh_step_release_gate_rerun_record[1]: "
            "manual_operator_command_record release_gate_rerun_record_ready=false "
            "artifact_content_present=true receipt_hash_present=true "
            "content_truth_validated=true acceptance_recorded=true approval_recorded=true"
            in text_approved_progression.stdout,
            text_approved_progression.stdout,
        )
        require(
            "artifact_evidence_package_release_readiness[1]: "
            "manual_operator_command_record release_blocking "
            "artifact_content_present=true receipt_hash_present=true "
            "content_truth_validated=true acceptance_recorded=true approval_recorded=true"
            in text_approved_progression.stdout,
            text_approved_progression.stdout,
        )
        require("receipt_intake_enabled: false" in text_approved_progression.stdout, text_approved_progression.stdout)
        require("release_allowed: false" in text_approved_progression.stdout, text_approved_progression.stdout)
        require("public_200_ok: false" in text_approved_progression.stdout, text_approved_progression.stdout)

        text_persisted_progression = run([
            str(cubulate),
            "public-200-receipt-artifact",
            "--artifact",
            "manual_operator_command_record",
            "--receipt-hash",
            artifact_sha256,
            "--artifact-content-file",
            str(artifact_path),
            "--content-truth-validated",
            "--acceptance-recorded",
            "--approval-recorded",
            "--package-persisted",
            "--validate",
            "--release-gate-summary",
            "--evidence-package-status",
            "--evidence-package-transition-audit",
            "--evidence-package-transition-sequence-guard",
            "--evidence-package-transition-fourth-step-approval",
            "--evidence-package-transition-fifth-step-persistence",
            "--evidence-package-transition-sixth-step-release-gate-rerun",
            "--evidence-package-transition-seventh-step-release-gate-rerun-record",
            "--evidence-package-release-readiness",
        ])
        require(
            text_persisted_progression.returncode == 0,
            "text package-persisted progression surfaces should pass",
        )
        require(
            "package_persisted_claimed: true" in text_persisted_progression.stdout,
            text_persisted_progression.stdout,
        )
        require(
            "selected_artifact_package_persisted_locally: true"
            in text_persisted_progression.stdout,
            text_persisted_progression.stdout,
        )
        require("persisted: true" in text_persisted_progression.stdout, text_persisted_progression.stdout)
        require(
            "artifact_release_gate_blocker[1]: "
            "manual_operator_command_record persisted_waiting_release_gate_rerun"
            in text_persisted_progression.stdout,
            text_persisted_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_status: blocked_release_gate_rerun_not_completed"
            in text_persisted_progression.stdout,
            text_persisted_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_next_blocking_stage: release_gate_rerun_not_completed"
            in text_persisted_progression.stdout,
            text_persisted_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_transition_next: rerun_release_gate_summary_offline"
            in text_persisted_progression.stdout,
            text_persisted_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_transition_sequence_guard_completed_step_count: 5"
            in text_persisted_progression.stdout,
            text_persisted_progression.stdout,
        )
        require(
            "artifact_evidence_package_transition_sequence_step[5]: "
            "persist_approved_receipt_package_offline completed"
            in text_persisted_progression.stdout,
            text_persisted_progression.stdout,
        )
        require(
            "artifact_evidence_package_transition_sequence_step[6]: "
            "rerun_release_gate_summary_offline blocked"
            in text_persisted_progression.stdout,
            text_persisted_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_transition_fifth_step_persistence_state: completed"
            in text_persisted_progression.stdout,
            text_persisted_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_transition_fifth_step_persistence_present_item_count: 6"
            in text_persisted_progression.stdout,
            text_persisted_progression.stdout,
        )
        require(
            "artifact_evidence_package_transition_fifth_step_persistence[1]: "
            "manual_operator_command_record persistence_ready=true "
            "artifact_content_present=true receipt_hash_present=true "
            "content_truth_validated=true acceptance_recorded=true approval_recorded=true "
            "package_persisted=true"
            in text_persisted_progression.stdout,
            text_persisted_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_transition_sixth_step_release_gate_rerun_present_item_count: 2"
            in text_persisted_progression.stdout,
            text_persisted_progression.stdout,
        )
        require(
            "artifact_evidence_package_transition_sixth_step_release_gate_rerun[1]: "
            "manual_operator_command_record release_gate_rerun_ready=false "
            "artifact_content_present=true receipt_hash_present=true "
            "content_truth_validated=true acceptance_recorded=true approval_recorded=true "
            "package_persisted=true"
            in text_persisted_progression.stdout,
            text_persisted_progression.stdout,
        )
        require(
            "artifact_evidence_package_transition_seventh_step_release_gate_rerun_record[1]: "
            "manual_operator_command_record release_gate_rerun_record_ready=false "
            "artifact_content_present=true receipt_hash_present=true "
            "content_truth_validated=true acceptance_recorded=true approval_recorded=true "
            "package_persisted=true"
            in text_persisted_progression.stdout,
            text_persisted_progression.stdout,
        )
        require(
            "artifact_evidence_package_release_readiness[1]: "
            "manual_operator_command_record release_blocking "
            "artifact_content_present=true receipt_hash_present=true "
            "content_truth_validated=true acceptance_recorded=true approval_recorded=true "
            "package_persisted=true"
            in text_persisted_progression.stdout,
            text_persisted_progression.stdout,
        )
        require("receipt_intake_enabled: false" in text_persisted_progression.stdout, text_persisted_progression.stdout)
        require("release_allowed: false" in text_persisted_progression.stdout, text_persisted_progression.stdout)
        require("public_200_ok: false" in text_persisted_progression.stdout, text_persisted_progression.stdout)

        text_release_gate_rerun_completed_progression = run([
            str(cubulate),
            "public-200-receipt-artifact",
            "--artifact",
            "manual_operator_command_record",
            "--receipt-hash",
            artifact_sha256,
            "--artifact-content-file",
            str(artifact_path),
            "--content-truth-validated",
            "--acceptance-recorded",
            "--approval-recorded",
            "--package-persisted",
            "--release-gate-rerun-completed",
            "--validate",
            "--release-gate-summary",
            "--evidence-package-status",
            "--evidence-package-transition-audit",
            "--evidence-package-transition-sequence-guard",
            "--evidence-package-transition-sixth-step-release-gate-rerun",
            "--evidence-package-transition-seventh-step-release-gate-rerun-record",
            "--evidence-package-release-readiness",
        ])
        require(
            text_release_gate_rerun_completed_progression.returncode == 0,
            "text release-gate-rerun-completed progression surfaces should pass",
        )
        require(
            "release_gate_rerun_completed_claimed: true"
            in text_release_gate_rerun_completed_progression.stdout,
            text_release_gate_rerun_completed_progression.stdout,
        )
        require(
            "selected_artifact_release_gate_rerun_completed_locally: true"
            in text_release_gate_rerun_completed_progression.stdout,
            text_release_gate_rerun_completed_progression.stdout,
        )
        require(
            "release_gate_rerun_completed: true"
            in text_release_gate_rerun_completed_progression.stdout,
            text_release_gate_rerun_completed_progression.stdout,
        )
        require(
            "artifact_release_gate_blocker[1]: "
            "manual_operator_command_record rerun_completed_waiting_rerun_record"
            in text_release_gate_rerun_completed_progression.stdout,
            text_release_gate_rerun_completed_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_status: "
            "blocked_release_gate_rerun_record_not_completed"
            in text_release_gate_rerun_completed_progression.stdout,
            text_release_gate_rerun_completed_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_next_blocking_stage: "
            "release_gate_rerun_record_not_completed"
            in text_release_gate_rerun_completed_progression.stdout,
            text_release_gate_rerun_completed_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_next_operator_step: "
            "record_offline_release_gate_summary_rerun_result"
            in text_release_gate_rerun_completed_progression.stdout,
            text_release_gate_rerun_completed_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_transition_next: "
            "record_release_gate_summary_rerun_offline"
            in text_release_gate_rerun_completed_progression.stdout,
            text_release_gate_rerun_completed_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_transition_sequence_guard_completed_step_count: 6"
            in text_release_gate_rerun_completed_progression.stdout,
            text_release_gate_rerun_completed_progression.stdout,
        )
        require(
            "artifact_evidence_package_transition_sequence_step[6]: "
            "rerun_release_gate_summary_offline completed"
            in text_release_gate_rerun_completed_progression.stdout,
            text_release_gate_rerun_completed_progression.stdout,
        )
        require(
            "artifact_evidence_package_transition_sequence_step[7]: "
            "record_release_gate_summary_rerun_offline blocked"
            in text_release_gate_rerun_completed_progression.stdout,
            text_release_gate_rerun_completed_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_transition_sixth_step_release_gate_rerun_state: completed"
            in text_release_gate_rerun_completed_progression.stdout,
            text_release_gate_rerun_completed_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_transition_sixth_step_release_gate_rerun_present_item_count: 6"
            in text_release_gate_rerun_completed_progression.stdout,
            text_release_gate_rerun_completed_progression.stdout,
        )
        require(
            "artifact_evidence_package_transition_sixth_step_release_gate_rerun[1]: "
            "manual_operator_command_record release_gate_rerun_ready=true "
            "artifact_content_present=true receipt_hash_present=true "
            "content_truth_validated=true acceptance_recorded=true approval_recorded=true "
            "package_persisted=true release_gate_rerun_complete=true"
            in text_release_gate_rerun_completed_progression.stdout,
            text_release_gate_rerun_completed_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_transition_seventh_step_release_gate_rerun_record_present_item_count: 5"
            in text_release_gate_rerun_completed_progression.stdout,
            text_release_gate_rerun_completed_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_transition_seventh_step_release_gate_rerun_record_missing_item_count: 1"
            in text_release_gate_rerun_completed_progression.stdout,
            text_release_gate_rerun_completed_progression.stdout,
        )
        require(
            "artifact_evidence_package_transition_seventh_step_release_gate_rerun_record_item[1]: "
            "sixth_step_release_gate_rerun_complete_marker present"
            in text_release_gate_rerun_completed_progression.stdout,
            text_release_gate_rerun_completed_progression.stdout,
        )
        require(
            "artifact_evidence_package_transition_seventh_step_release_gate_rerun_record_item[2]: "
            "release_gate_summary_rerun_recorded_marker missing"
            in text_release_gate_rerun_completed_progression.stdout,
            text_release_gate_rerun_completed_progression.stdout,
        )
        require(
            "artifact_evidence_package_transition_seventh_step_release_gate_rerun_record[1]: "
            "manual_operator_command_record release_gate_rerun_record_ready=false "
            "artifact_content_present=true receipt_hash_present=true "
            "content_truth_validated=true acceptance_recorded=true approval_recorded=true "
            "package_persisted=true prerequisite_release_gate_rerun_complete=true "
            "release_gate_rerun_complete=true"
            in text_release_gate_rerun_completed_progression.stdout,
            text_release_gate_rerun_completed_progression.stdout,
        )
        require(
            "artifact_evidence_package_release_readiness[1]: "
            "manual_operator_command_record release_blocking "
            "artifact_content_present=true receipt_hash_present=true "
            "content_truth_validated=true acceptance_recorded=true approval_recorded=true "
            "package_persisted=true release_gate_rerun_complete=true"
            in text_release_gate_rerun_completed_progression.stdout,
            text_release_gate_rerun_completed_progression.stdout,
        )
        require(
            "receipt_intake_enabled: false"
            in text_release_gate_rerun_completed_progression.stdout,
            text_release_gate_rerun_completed_progression.stdout,
        )
        require(
            "release_allowed: false"
            in text_release_gate_rerun_completed_progression.stdout,
            text_release_gate_rerun_completed_progression.stdout,
        )
        require(
            "public_200_ok: false"
            in text_release_gate_rerun_completed_progression.stdout,
            text_release_gate_rerun_completed_progression.stdout,
        )

        text_invalid_release_gate_rerun_completed_claim = run([
            str(cubulate),
            "public-200-receipt-artifact",
            "--artifact",
            "manual_operator_command_record",
            "--receipt-hash",
            artifact_sha256,
            "--artifact-content-file",
            str(artifact_path),
            "--content-truth-validated",
            "--acceptance-recorded",
            "--approval-recorded",
            "--release-gate-rerun-completed",
            "--validate",
        ])
        require(
            text_invalid_release_gate_rerun_completed_claim.returncode == 1,
            "text release-gate-rerun-completed claim without persistence progression should fail",
        )
        require(
            "release_gate_rerun_completed_claimed: true"
            in text_invalid_release_gate_rerun_completed_claim.stdout,
            text_invalid_release_gate_rerun_completed_claim.stdout,
        )
        require(
            "selected_artifact_release_gate_rerun_completed_locally: false"
            in text_invalid_release_gate_rerun_completed_claim.stdout,
            text_invalid_release_gate_rerun_completed_claim.stdout,
        )
        require(
            "release_gate_rerun_completed: false"
            in text_invalid_release_gate_rerun_completed_claim.stdout,
            text_invalid_release_gate_rerun_completed_claim.stdout,
        )

        text_release_gate_rerun_recorded_progression = run([
            str(cubulate),
            "public-200-receipt-artifact",
            "--artifact",
            "manual_operator_command_record",
            "--receipt-hash",
            artifact_sha256,
            "--artifact-content-file",
            str(artifact_path),
            "--content-truth-validated",
            "--acceptance-recorded",
            "--approval-recorded",
            "--package-persisted",
            "--release-gate-rerun-completed",
            "--release-gate-rerun-recorded",
            "--validate",
            "--release-gate-summary",
            "--evidence-package-status",
            "--evidence-package-transition-audit",
            "--evidence-package-transition-sequence-guard",
            "--evidence-package-transition-sixth-step-release-gate-rerun",
            "--evidence-package-transition-seventh-step-release-gate-rerun-record",
            "--evidence-package-release-readiness",
        ])
        require(
            text_release_gate_rerun_recorded_progression.returncode == 0,
            "text release-gate-rerun-recorded progression surfaces should pass",
        )
        require(
            "release_gate_rerun_recorded_claimed: true"
            in text_release_gate_rerun_recorded_progression.stdout,
            text_release_gate_rerun_recorded_progression.stdout,
        )
        require(
            "selected_artifact_release_gate_rerun_recorded_locally: true"
            in text_release_gate_rerun_recorded_progression.stdout,
            text_release_gate_rerun_recorded_progression.stdout,
        )
        require(
            "release_gate_rerun_recorded: true"
            in text_release_gate_rerun_recorded_progression.stdout,
            text_release_gate_rerun_recorded_progression.stdout,
        )
        require(
            "receipt_artifact_release_gate_status: ready_local_only"
            in text_release_gate_rerun_recorded_progression.stdout,
            text_release_gate_rerun_recorded_progression.stdout,
        )
        require(
            "artifact_release_gate_blocker[1]: "
            "manual_operator_command_record local_evidence_complete_non_authoritative"
            in text_release_gate_rerun_recorded_progression.stdout,
            text_release_gate_rerun_recorded_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_transition_sequence_guard_completed_step_count: 7"
            in text_release_gate_rerun_recorded_progression.stdout,
            text_release_gate_rerun_recorded_progression.stdout,
        )
        require(
            "artifact_evidence_package_transition_sequence_step[7]: "
            "record_release_gate_summary_rerun_offline completed"
            in text_release_gate_rerun_recorded_progression.stdout,
            text_release_gate_rerun_recorded_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_transition_seventh_step_release_gate_rerun_record_state: completed"
            in text_release_gate_rerun_recorded_progression.stdout,
            text_release_gate_rerun_recorded_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_transition_seventh_step_release_gate_rerun_record_present_item_count: 6"
            in text_release_gate_rerun_recorded_progression.stdout,
            text_release_gate_rerun_recorded_progression.stdout,
        )
        require(
            "artifact_evidence_package_transition_sixth_step_release_gate_rerun[1]: "
            "manual_operator_command_record release_gate_rerun_ready=true "
            "artifact_content_present=true receipt_hash_present=true "
            "content_truth_validated=true acceptance_recorded=true approval_recorded=true "
            "package_persisted=true release_gate_rerun_complete=true "
            "release_gate_rerun_recorded=true"
            in text_release_gate_rerun_recorded_progression.stdout,
            text_release_gate_rerun_recorded_progression.stdout,
        )
        require(
            "artifact_evidence_package_transition_seventh_step_release_gate_rerun_record[1]: "
            "manual_operator_command_record release_gate_rerun_record_ready=true "
            "artifact_content_present=true receipt_hash_present=true "
            "content_truth_validated=true acceptance_recorded=true approval_recorded=true "
            "package_persisted=true prerequisite_release_gate_rerun_complete=true "
            "release_gate_rerun_complete=true release_gate_rerun_recorded=true"
            in text_release_gate_rerun_recorded_progression.stdout,
            text_release_gate_rerun_recorded_progression.stdout,
        )
        require(
            "receipt_artifact_evidence_package_release_readiness: ready_local_only"
            in text_release_gate_rerun_recorded_progression.stdout,
            text_release_gate_rerun_recorded_progression.stdout,
        )
        require(
            "artifact_evidence_package_release_readiness[1]: "
            "manual_operator_command_record release_ready "
            "artifact_content_present=true receipt_hash_present=true "
            "content_truth_validated=true acceptance_recorded=true approval_recorded=true "
            "package_persisted=true release_gate_rerun_complete=true "
            "release_gate_rerun_recorded=true"
            in text_release_gate_rerun_recorded_progression.stdout,
            text_release_gate_rerun_recorded_progression.stdout,
        )

        text_invalid_release_gate_rerun_recorded_claim = run([
            str(cubulate),
            "public-200-receipt-artifact",
            "--artifact",
            "manual_operator_command_record",
            "--receipt-hash",
            artifact_sha256,
            "--artifact-content-file",
            str(artifact_path),
            "--content-truth-validated",
            "--acceptance-recorded",
            "--approval-recorded",
            "--package-persisted",
            "--release-gate-rerun-recorded",
            "--validate",
        ])
        require(
            text_invalid_release_gate_rerun_recorded_claim.returncode == 1,
            "text release-gate-rerun-recorded claim without rerun-completed progression should fail",
        )
        require(
            "release_gate_rerun_recorded_claimed: true"
            in text_invalid_release_gate_rerun_recorded_claim.stdout,
            text_invalid_release_gate_rerun_recorded_claim.stdout,
        )
        require(
            "selected_artifact_release_gate_rerun_recorded_locally: false"
            in text_invalid_release_gate_rerun_recorded_claim.stdout,
            text_invalid_release_gate_rerun_recorded_claim.stdout,
        )
        require(
            "release_gate_rerun_recorded: false"
            in text_invalid_release_gate_rerun_recorded_claim.stdout,
            text_invalid_release_gate_rerun_recorded_claim.stdout,
        )

    code, unknown_template = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "unknown_record",
        "--template",
        "--json",
    ])
    require(code == 1, "unknown artifact template request should fail")
    require(unknown_template["requested_artifact_known"] is False, unknown_template)
    require(unknown_template["artifact_template_requested"] is True, unknown_template)
    require(unknown_template["receipt_artifact_template_count"] == 0, unknown_template)
    assert_closed_public_state(unknown_template)

    code, unknown_audit = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "unknown_record",
        "--template-audit",
        "--json",
    ])
    require(code == 1, "unknown artifact template audit request should fail")
    require(unknown_audit["requested_artifact_known"] is False, unknown_audit)
    require(unknown_audit["artifact_template_audit_requested"] is True, unknown_audit)
    require(unknown_audit["receipt_artifact_template_audit_count"] == 0, unknown_audit)
    assert_closed_public_state(unknown_audit)

    code, unknown_manifest = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "unknown_record",
        "--bundle-manifest",
        "--json",
    ])
    require(code == 1, "unknown artifact bundle manifest preview should fail")
    require(unknown_manifest["requested_artifact_known"] is False, unknown_manifest)
    require(unknown_manifest["artifact_bundle_manifest_requested"] is True, unknown_manifest)
    require(unknown_manifest["receipt_artifact_bundle_manifest_preview"]["bundle_manifest_artifact_count"] == 0, unknown_manifest)
    assert_closed_public_state(unknown_manifest)

    code, unknown_manifest_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "unknown_record",
        "--bundle-manifest-check",
        "--bundle-manifest-fingerprint",
        single_manifest_fingerprint,
        "--json",
    ])
    require(code == 1, "unknown artifact bundle manifest consistency check should fail")
    require(unknown_manifest_check["requested_artifact_known"] is False, unknown_manifest_check)
    require(unknown_manifest_check["artifact_bundle_manifest_check_requested"] is True, unknown_manifest_check)
    require(unknown_manifest_check["bundle_manifest_consistency_check_passed"] is False, unknown_manifest_check)
    assert_closed_public_state(unknown_manifest_check)

    code, unknown_checklist_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "unknown_record",
        "--readiness-checklist-check",
        "--readiness-checklist-fingerprint",
        all_readiness_fingerprint,
        "--json",
    ])
    require(code == 1, "unknown artifact readiness checklist consistency check should fail")
    require(unknown_checklist_check["requested_artifact_known"] is False, unknown_checklist_check)
    require(unknown_checklist_check["artifact_readiness_checklist_check_requested"] is True, unknown_checklist_check)
    require(unknown_checklist_check["readiness_checklist_consistency_check_passed"] is False, unknown_checklist_check)
    assert_readiness_checklist(unknown_checklist_check, 0, set(), requested=False)
    assert_closed_public_state(unknown_checklist_check)

    code, unknown_checklist = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "unknown_record",
        "--readiness-checklist",
        "--json",
    ])
    require(code == 1, "unknown artifact readiness checklist should fail locally")
    require(unknown_checklist["requested_artifact_known"] is False, unknown_checklist)
    assert_readiness_checklist(unknown_checklist, 0, set(), requested=True)
    assert_closed_public_state(unknown_checklist)

    code, unknown_release_summary = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "unknown_record",
        "--release-gate-summary",
        "--json",
    ])
    require(code == 1, "unknown artifact release gate summary should fail locally")
    require(unknown_release_summary["requested_artifact_known"] is False, unknown_release_summary)
    assert_release_gate_summary(unknown_release_summary, 0, set(), requested=True)
    assert_closed_public_state(unknown_release_summary)

    code, unknown_release_summary_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "unknown_record",
        "--release-gate-summary-check",
        "--release-gate-summary-fingerprint",
        all_release_gate_summary_fingerprint,
        "--json",
    ])
    require(code == 1, "unknown artifact release gate summary consistency check should fail")
    require(unknown_release_summary_check["requested_artifact_known"] is False, unknown_release_summary_check)
    require(
        unknown_release_summary_check["artifact_release_gate_summary_check_requested"] is True,
        unknown_release_summary_check,
    )
    require(
        unknown_release_summary_check["release_gate_summary_consistency_check_passed"] is False,
        unknown_release_summary_check,
    )
    assert_release_gate_summary(unknown_release_summary_check, 0, set(), requested=False)
    assert_closed_public_state(unknown_release_summary_check)

    code, unknown_evidence_status = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "unknown_record",
        "--evidence-package-status",
        "--json",
    ])
    require(code == 1, "unknown artifact evidence package status should fail locally")
    require(unknown_evidence_status["requested_artifact_known"] is False, unknown_evidence_status)
    assert_evidence_package_status(unknown_evidence_status, 0, set(), requested=True)
    assert_closed_public_state(unknown_evidence_status)

    code, unknown_evidence_status_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "unknown_record",
        "--evidence-package-status-check",
        "--evidence-package-status-fingerprint",
        all_evidence_package_status_fingerprint,
        "--json",
    ])
    require(code == 1, "unknown artifact evidence package status check should fail locally")
    require(unknown_evidence_status_check["requested_artifact_known"] is False, unknown_evidence_status_check)
    require(
        unknown_evidence_status_check["artifact_evidence_package_status_check_requested"] is True,
        unknown_evidence_status_check,
    )
    require(
        unknown_evidence_status_check["evidence_package_status_consistency_check_passed"] is False,
        unknown_evidence_status_check,
    )
    assert_evidence_package_status(unknown_evidence_status_check, 0, set(), requested=False)
    assert_evidence_package_transition_audit(unknown_evidence_status_check, 0, set(), requested=False)
    assert_closed_public_state(unknown_evidence_status_check)

    code, unknown_transition_audit_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "unknown_record",
        "--evidence-package-transition-audit-check",
        "--evidence-package-transition-audit-fingerprint",
        all_transition_audit_fingerprint,
        "--json",
    ])
    require(code == 1, "unknown artifact transition audit check should fail locally")
    require(unknown_transition_audit_check["requested_artifact_known"] is False, unknown_transition_audit_check)
    require(
        unknown_transition_audit_check[
            "artifact_evidence_package_transition_audit_check_requested"
        ]
        is True,
        unknown_transition_audit_check,
    )
    require(
        unknown_transition_audit_check[
            "evidence_package_transition_audit_consistency_check_passed"
        ]
        is False,
        unknown_transition_audit_check,
    )
    assert_evidence_package_transition_audit(unknown_transition_audit_check, 0, set(), requested=False)
    assert_evidence_package_transition_sequence_guard(
        unknown_transition_audit_check,
        0,
        set(),
        requested=False,
    )
    assert_closed_public_state(unknown_transition_audit_check)

    code, unknown_transition_sequence_guard_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "unknown_record",
        "--evidence-package-transition-sequence-guard-check",
        "--evidence-package-transition-sequence-guard-fingerprint",
        all_transition_sequence_guard_fingerprint,
        "--json",
    ])
    require(code == 1, "unknown artifact transition sequence guard check should fail locally")
    require(
        unknown_transition_sequence_guard_check["requested_artifact_known"] is False,
        unknown_transition_sequence_guard_check,
    )
    require(
        unknown_transition_sequence_guard_check[
            "artifact_evidence_package_transition_sequence_guard_check_requested"
        ]
        is True,
        unknown_transition_sequence_guard_check,
    )
    require(
        unknown_transition_sequence_guard_check[
            "evidence_package_transition_sequence_guard_consistency_check_passed"
        ]
        is False,
        unknown_transition_sequence_guard_check,
    )
    assert_evidence_package_transition_sequence_guard(
        unknown_transition_sequence_guard_check,
        0,
        set(),
        requested=False,
    )
    assert_evidence_package_transition_first_step_handoff(
        unknown_transition_sequence_guard_check,
        0,
        set(),
        requested=False,
    )
    assert_evidence_package_transition_second_step_truth_validation(
        unknown_transition_sequence_guard_check,
        0,
        set(),
        requested=False,
    )
    assert_closed_public_state(unknown_transition_sequence_guard_check)

    code, unknown_transition_first_step_handoff_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "unknown_record",
        "--evidence-package-transition-first-step-handoff-check",
        "--evidence-package-transition-first-step-handoff-fingerprint",
        all_transition_first_step_handoff_fingerprint,
        "--json",
    ])
    require(code == 1, "unknown artifact transition first-step handoff check should fail locally")
    require(
        unknown_transition_first_step_handoff_check["requested_artifact_known"] is False,
        unknown_transition_first_step_handoff_check,
    )
    require(
        unknown_transition_first_step_handoff_check[
            "artifact_evidence_package_transition_first_step_handoff_check_requested"
        ]
        is True,
        unknown_transition_first_step_handoff_check,
    )
    require(
        unknown_transition_first_step_handoff_check[
            "evidence_package_transition_first_step_handoff_consistency_check_passed"
        ]
        is False,
        unknown_transition_first_step_handoff_check,
    )
    assert_evidence_package_transition_first_step_handoff(
        unknown_transition_first_step_handoff_check,
        0,
        set(),
        requested=False,
    )
    assert_evidence_package_transition_second_step_truth_validation(
        unknown_transition_first_step_handoff_check,
        0,
        set(),
        requested=False,
    )
    assert_closed_public_state(unknown_transition_first_step_handoff_check)

    code, unknown_transition_second_step_truth_validation_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "unknown_record",
        "--evidence-package-transition-second-step-truth-validation-check",
        "--evidence-package-transition-second-step-truth-validation-fingerprint",
        all_transition_second_step_truth_validation_fingerprint,
        "--json",
    ])
    require(code == 1, "unknown artifact transition second-step truth-validation check should fail locally")
    require(
        unknown_transition_second_step_truth_validation_check["requested_artifact_known"] is False,
        unknown_transition_second_step_truth_validation_check,
    )
    require(
        unknown_transition_second_step_truth_validation_check[
            "artifact_evidence_package_transition_second_step_truth_validation_check_requested"
        ]
        is True,
        unknown_transition_second_step_truth_validation_check,
    )
    require(
        unknown_transition_second_step_truth_validation_check[
            "evidence_package_transition_second_step_truth_validation_consistency_check_passed"
        ]
        is False,
        unknown_transition_second_step_truth_validation_check,
    )
    assert_evidence_package_transition_second_step_truth_validation(
        unknown_transition_second_step_truth_validation_check,
        0,
        set(),
        requested=False,
    )
    assert_evidence_package_transition_third_step_acceptance(
        unknown_transition_second_step_truth_validation_check,
        0,
        set(),
        requested=False,
    )
    assert_evidence_package_transition_fourth_step_approval(
        unknown_transition_second_step_truth_validation_check,
        0,
        set(),
        requested=False,
    )
    assert_evidence_package_transition_fifth_step_persistence(
        unknown_transition_second_step_truth_validation_check,
        0,
        set(),
        requested=False,
    )
    assert_closed_public_state(unknown_transition_second_step_truth_validation_check)

    code, unknown_transition_third_step_acceptance_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "unknown_record",
        "--evidence-package-transition-third-step-acceptance-check",
        "--evidence-package-transition-third-step-acceptance-fingerprint",
        all_transition_third_step_acceptance_fingerprint,
        "--json",
    ])
    require(code == 1, "unknown artifact transition third-step acceptance check should fail locally")
    require(
        unknown_transition_third_step_acceptance_check["requested_artifact_known"] is False,
        unknown_transition_third_step_acceptance_check,
    )
    require(
        unknown_transition_third_step_acceptance_check[
            "artifact_evidence_package_transition_third_step_acceptance_check_requested"
        ]
        is True,
        unknown_transition_third_step_acceptance_check,
    )
    require(
        unknown_transition_third_step_acceptance_check[
            "evidence_package_transition_third_step_acceptance_consistency_check_passed"
        ]
        is False,
        unknown_transition_third_step_acceptance_check,
    )
    assert_evidence_package_transition_third_step_acceptance(
        unknown_transition_third_step_acceptance_check,
        0,
        set(),
        requested=False,
    )
    assert_evidence_package_transition_fourth_step_approval(
        unknown_transition_third_step_acceptance_check,
        0,
        set(),
        requested=False,
    )
    assert_evidence_package_transition_fifth_step_persistence(
        unknown_transition_third_step_acceptance_check,
        0,
        set(),
        requested=False,
    )
    assert_closed_public_state(unknown_transition_third_step_acceptance_check)

    code, unknown_transition_fourth_step_approval_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "unknown_record",
        "--evidence-package-transition-fourth-step-approval-check",
        "--evidence-package-transition-fourth-step-approval-fingerprint",
        all_transition_fourth_step_approval_fingerprint,
        "--json",
    ])
    require(code == 1, "unknown artifact transition fourth-step approval check should fail locally")
    require(
        unknown_transition_fourth_step_approval_check["requested_artifact_known"] is False,
        unknown_transition_fourth_step_approval_check,
    )
    require(
        unknown_transition_fourth_step_approval_check[
            "artifact_evidence_package_transition_fourth_step_approval_check_requested"
        ]
        is True,
        unknown_transition_fourth_step_approval_check,
    )
    require(
        unknown_transition_fourth_step_approval_check[
            "evidence_package_transition_fourth_step_approval_consistency_check_passed"
        ]
        is False,
        unknown_transition_fourth_step_approval_check,
    )
    assert_evidence_package_transition_fourth_step_approval(
        unknown_transition_fourth_step_approval_check,
        0,
        set(),
        requested=False,
    )
    assert_evidence_package_transition_fifth_step_persistence(
        unknown_transition_fourth_step_approval_check,
        0,
        set(),
        requested=False,
    )
    assert_closed_public_state(unknown_transition_fourth_step_approval_check)

    code, unknown_transition_audit = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "unknown_record",
        "--evidence-package-transition-audit",
        "--json",
    ])
    require(code == 1, "unknown artifact evidence package transition audit should fail locally")
    require(unknown_transition_audit["requested_artifact_known"] is False, unknown_transition_audit)
    assert_evidence_package_transition_audit(
        unknown_transition_audit,
        0,
        set(),
        requested=True,
    )
    assert_evidence_package_transition_sequence_guard(
        unknown_transition_audit,
        0,
        set(),
        requested=False,
    )
    assert_closed_public_state(unknown_transition_audit)

    code, unknown_transition_sequence_guard = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "unknown_record",
        "--evidence-package-transition-sequence-guard",
        "--json",
    ])
    require(code == 1, "unknown artifact transition sequence guard should fail locally")
    require(
        unknown_transition_sequence_guard["requested_artifact_known"] is False,
        unknown_transition_sequence_guard,
    )
    assert_evidence_package_transition_sequence_guard(
        unknown_transition_sequence_guard,
        0,
        set(),
        requested=True,
    )
    assert_closed_public_state(unknown_transition_sequence_guard)

    code, unknown_transition_first_step_handoff = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "unknown_record",
        "--evidence-package-transition-first-step-handoff",
        "--json",
    ])
    require(code == 1, "unknown artifact transition first-step handoff should fail locally")
    require(
        unknown_transition_first_step_handoff["requested_artifact_known"] is False,
        unknown_transition_first_step_handoff,
    )
    assert_evidence_package_transition_first_step_handoff(
        unknown_transition_first_step_handoff,
        0,
        set(),
        requested=True,
    )
    assert_evidence_package_transition_second_step_truth_validation(
        unknown_transition_first_step_handoff,
        0,
        set(),
        requested=False,
    )
    assert_closed_public_state(unknown_transition_first_step_handoff)

    code, unknown_transition_second_step_truth_validation = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "unknown_record",
        "--evidence-package-transition-second-step-truth-validation",
        "--json",
    ])
    require(code == 1, "unknown artifact transition second-step truth-validation should fail locally")
    require(
        unknown_transition_second_step_truth_validation["requested_artifact_known"] is False,
        unknown_transition_second_step_truth_validation,
    )
    assert_evidence_package_transition_second_step_truth_validation(
        unknown_transition_second_step_truth_validation,
        0,
        set(),
        requested=True,
    )
    assert_evidence_package_transition_third_step_acceptance(
        unknown_transition_second_step_truth_validation,
        0,
        set(),
        requested=False,
    )
    assert_evidence_package_transition_fourth_step_approval(
        unknown_transition_second_step_truth_validation,
        0,
        set(),
        requested=False,
    )
    assert_evidence_package_transition_fifth_step_persistence(
        unknown_transition_second_step_truth_validation,
        0,
        set(),
        requested=False,
    )
    assert_closed_public_state(unknown_transition_second_step_truth_validation)

    code, unknown_transition_third_step_acceptance = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "unknown_record",
        "--evidence-package-transition-third-step-acceptance",
        "--json",
    ])
    require(code == 1, "unknown artifact transition third-step acceptance should fail locally")
    require(
        unknown_transition_third_step_acceptance["requested_artifact_known"] is False,
        unknown_transition_third_step_acceptance,
    )
    assert_evidence_package_transition_third_step_acceptance(
        unknown_transition_third_step_acceptance,
        0,
        set(),
        requested=True,
    )
    assert_evidence_package_transition_fourth_step_approval(
        unknown_transition_third_step_acceptance,
        0,
        set(),
        requested=False,
    )
    assert_evidence_package_transition_fifth_step_persistence(
        unknown_transition_third_step_acceptance,
        0,
        set(),
        requested=False,
    )
    assert_closed_public_state(unknown_transition_third_step_acceptance)

    code, unknown_transition_fourth_step_approval = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "unknown_record",
        "--evidence-package-transition-fourth-step-approval",
        "--json",
    ])
    require(code == 1, "unknown artifact transition fourth-step approval should fail locally")
    require(
        unknown_transition_fourth_step_approval["requested_artifact_known"] is False,
        unknown_transition_fourth_step_approval,
    )
    assert_evidence_package_transition_fourth_step_approval(
        unknown_transition_fourth_step_approval,
        0,
        set(),
        requested=True,
    )
    assert_evidence_package_transition_fifth_step_persistence(
        unknown_transition_fourth_step_approval,
        0,
        set(),
        requested=False,
    )
    assert_closed_public_state(unknown_transition_fourth_step_approval)

    code, unknown_transition_fifth_step_persistence_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "unknown_record",
        "--evidence-package-transition-fifth-step-persistence-check",
        "--evidence-package-transition-fifth-step-persistence-fingerprint",
        all_transition_fifth_step_persistence_fingerprint,
        "--json",
    ])
    require(code == 1, "unknown artifact transition fifth-step persistence check should fail locally")
    require(
        unknown_transition_fifth_step_persistence_check["requested_artifact_known"] is False,
        unknown_transition_fifth_step_persistence_check,
    )
    require(
        unknown_transition_fifth_step_persistence_check[
            "artifact_evidence_package_transition_fifth_step_persistence_check_requested"
        ]
        is True,
        unknown_transition_fifth_step_persistence_check,
    )
    require(
        unknown_transition_fifth_step_persistence_check[
            "evidence_package_transition_fifth_step_persistence_consistency_check_passed"
        ]
        is False,
        unknown_transition_fifth_step_persistence_check,
    )
    assert_evidence_package_transition_fifth_step_persistence(
        unknown_transition_fifth_step_persistence_check,
        0,
        set(),
        requested=False,
    )
    assert_closed_public_state(unknown_transition_fifth_step_persistence_check)

    code, unknown_transition_fifth_step_persistence = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "unknown_record",
        "--evidence-package-transition-fifth-step-persistence",
        "--json",
    ])
    require(code == 1, "unknown artifact transition fifth-step persistence should fail locally")
    require(
        unknown_transition_fifth_step_persistence["requested_artifact_known"] is False,
        unknown_transition_fifth_step_persistence,
    )
    assert_evidence_package_transition_fifth_step_persistence(
        unknown_transition_fifth_step_persistence,
        0,
        set(),
        requested=True,
    )
    assert_closed_public_state(unknown_transition_fifth_step_persistence)

    code, unknown_transition_sixth_step_release_gate_rerun_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "unknown_record",
        "--evidence-package-transition-sixth-step-release-gate-rerun-check",
        "--evidence-package-transition-sixth-step-release-gate-rerun-fingerprint",
        all_transition_sixth_step_release_gate_rerun_fingerprint,
        "--json",
    ])
    require(code == 1, "unknown artifact transition sixth-step release gate rerun check should fail locally")
    require(
        unknown_transition_sixth_step_release_gate_rerun_check["requested_artifact_known"]
        is False,
        unknown_transition_sixth_step_release_gate_rerun_check,
    )
    require(
        unknown_transition_sixth_step_release_gate_rerun_check[
            "artifact_evidence_package_transition_sixth_step_release_gate_rerun_check_requested"
        ]
        is True,
        unknown_transition_sixth_step_release_gate_rerun_check,
    )
    require(
        unknown_transition_sixth_step_release_gate_rerun_check[
            "evidence_package_transition_sixth_step_release_gate_rerun_consistency_check_passed"
        ]
        is False,
        unknown_transition_sixth_step_release_gate_rerun_check,
    )
    assert_evidence_package_transition_sixth_step_release_gate_rerun(
        unknown_transition_sixth_step_release_gate_rerun_check,
        0,
        set(),
        requested=False,
    )
    assert_closed_public_state(unknown_transition_sixth_step_release_gate_rerun_check)

    code, unknown_transition_sixth_step_release_gate_rerun = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "unknown_record",
        "--evidence-package-transition-sixth-step-release-gate-rerun",
        "--json",
    ])
    require(code == 1, "unknown artifact transition sixth-step release gate rerun should fail locally")
    require(
        unknown_transition_sixth_step_release_gate_rerun["requested_artifact_known"] is False,
        unknown_transition_sixth_step_release_gate_rerun,
    )
    assert_evidence_package_transition_sixth_step_release_gate_rerun(
        unknown_transition_sixth_step_release_gate_rerun,
        0,
        set(),
        requested=True,
    )
    assert_closed_public_state(unknown_transition_sixth_step_release_gate_rerun)

    code, unknown_transition_seventh_step_release_gate_rerun_record_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "unknown_record",
        "--evidence-package-transition-seventh-step-release-gate-rerun-record-check",
        "--evidence-package-transition-seventh-step-release-gate-rerun-record-fingerprint",
        all_transition_seventh_step_release_gate_rerun_record_fingerprint,
        "--json",
    ])
    require(code == 1, "unknown artifact transition seventh-step release gate rerun record check should fail locally")
    require(
        unknown_transition_seventh_step_release_gate_rerun_record_check[
            "requested_artifact_known"
        ]
        is False,
        unknown_transition_seventh_step_release_gate_rerun_record_check,
    )
    require(
        unknown_transition_seventh_step_release_gate_rerun_record_check[
            "artifact_evidence_package_transition_seventh_step_release_gate_rerun_record_check_requested"
        ]
        is True,
        unknown_transition_seventh_step_release_gate_rerun_record_check,
    )
    require(
        unknown_transition_seventh_step_release_gate_rerun_record_check[
            "evidence_package_transition_seventh_step_release_gate_rerun_record_consistency_check_passed"
        ]
        is False,
        unknown_transition_seventh_step_release_gate_rerun_record_check,
    )
    assert_evidence_package_transition_seventh_step_release_gate_rerun_record(
        unknown_transition_seventh_step_release_gate_rerun_record_check,
        0,
        set(),
        requested=False,
    )
    assert_closed_public_state(unknown_transition_seventh_step_release_gate_rerun_record_check)

    code, unknown_transition_seventh_step_release_gate_rerun_record = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "unknown_record",
        "--evidence-package-transition-seventh-step-release-gate-rerun-record",
        "--json",
    ])
    require(code == 1, "unknown artifact transition seventh-step release gate rerun record should fail locally")
    require(
        unknown_transition_seventh_step_release_gate_rerun_record["requested_artifact_known"]
        is False,
        unknown_transition_seventh_step_release_gate_rerun_record,
    )
    assert_evidence_package_transition_seventh_step_release_gate_rerun_record(
        unknown_transition_seventh_step_release_gate_rerun_record,
        0,
        set(),
        requested=True,
    )
    assert_closed_public_state(unknown_transition_seventh_step_release_gate_rerun_record)

    code, unknown_release_readiness_check = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "unknown_record",
        "--evidence-package-release-readiness-check",
        "--evidence-package-release-readiness-fingerprint",
        all_release_readiness_fingerprint,
        "--json",
    ])
    require(code == 1, "unknown artifact release readiness check should fail locally")
    require(
        unknown_release_readiness_check["requested_artifact_known"] is False,
        unknown_release_readiness_check,
    )
    require(
        unknown_release_readiness_check["artifact_evidence_package_release_readiness_check_requested"]
        is True,
        unknown_release_readiness_check,
    )
    require(
        unknown_release_readiness_check["evidence_package_release_readiness_consistency_check_passed"]
        is False,
        unknown_release_readiness_check,
    )
    assert_evidence_package_release_readiness(
        unknown_release_readiness_check,
        0,
        set(),
        requested=False,
    )
    assert_closed_public_state(unknown_release_readiness_check)

    code, unknown_release_readiness = run_json([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "unknown_record",
        "--evidence-package-release-readiness",
        "--json",
    ])
    require(code == 1, "unknown artifact release readiness should fail locally")
    require(
        unknown_release_readiness["requested_artifact_known"] is False,
        unknown_release_readiness,
    )
    assert_evidence_package_release_readiness(
        unknown_release_readiness,
        0,
        set(),
        requested=True,
    )
    assert_closed_public_state(unknown_release_readiness)

    text = run([str(cubulate), "public-200-receipt-artifact", "--validate"])
    require(text.returncode == 1, "text validation without artifact/hash should fail")
    require("public_200_ok: false" in text.stdout, text.stdout)
    require("receipt_intake_enabled: false" in text.stdout, text.stdout)
    text_template = run([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "operator_approval_record",
        "--template",
    ])
    require(text_template.returncode == 0, "text template for known artifact should pass")
    require("artifact_template_requested: true" in text_template.stdout, text_template.stdout)
    require("receipt_artifact_template_count: 1" in text_template.stdout, text_template.stdout)
    require("artifact_template[1]: operator_approval_record" in text_template.stdout, text_template.stdout)
    text_audit = run([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "operator_approval_record",
        "--template-audit",
    ])
    require(text_audit.returncode == 0, "text template audit for known artifact should pass")
    require("artifact_template_audit_requested: true" in text_audit.stdout, text_audit.stdout)
    require("receipt_artifact_template_audit_count: 1" in text_audit.stdout, text_audit.stdout)
    require("artifact_template_audit[1]: operator_approval_record fnv1a64:" in text_audit.stdout, text_audit.stdout)
    text_manifest = run([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "manual_operator_command_record",
        "--bundle-manifest",
    ])
    require(text_manifest.returncode == 0, "text bundle manifest preview for known artifact should pass")
    require("artifact_bundle_manifest_requested: true" in text_manifest.stdout, text_manifest.stdout)
    require("receipt_artifact_bundle_manifest_artifact_count: 1" in text_manifest.stdout, text_manifest.stdout)
    require("artifact_bundle_manifest[1]: manual_operator_command_record fnv1a64:" in text_manifest.stdout, text_manifest.stdout)
    text_manifest_check = run([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "manual_operator_command_record",
        "--bundle-manifest-check",
        "--bundle-manifest-fingerprint",
        single_manifest_fingerprint,
    ])
    require(text_manifest_check.returncode == 0, "text bundle manifest check for known artifact should pass")
    require("artifact_bundle_manifest_check_requested: true" in text_manifest_check.stdout, text_manifest_check.stdout)
    require("bundle_manifest_fingerprint_supplied: true" in text_manifest_check.stdout, text_manifest_check.stdout)
    require("bundle_manifest_consistency_check_passed: true" in text_manifest_check.stdout, text_manifest_check.stdout)
    text_checklist = run([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "public_200_route_test_report",
        "--readiness-checklist",
    ])
    require(text_checklist.returncode == 0, "text readiness checklist for known artifact should pass")
    require("artifact_readiness_checklist_requested: true" in text_checklist.stdout, text_checklist.stdout)
    require(
        "receipt_artifact_readiness_checklist_item_count: 1" in text_checklist.stdout,
        text_checklist.stdout,
    )
    require(
        "receipt_artifact_readiness_checklist_fingerprint: fnv1a64:" in text_checklist.stdout,
        text_checklist.stdout,
    )
    require(
        "artifact_readiness_checklist[1]: public_200_route_test_report release_blocking"
        in text_checklist.stdout,
        text_checklist.stdout,
    )
    text_checklist_check = run([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "public_200_route_test_report",
        "--readiness-checklist-check",
        "--readiness-checklist-fingerprint",
        single_readiness_fingerprint,
    ])
    require(text_checklist_check.returncode == 0, "text readiness checklist check should pass")
    require(
        "artifact_readiness_checklist_check_requested: true" in text_checklist_check.stdout,
        text_checklist_check.stdout,
    )
    require(
        "readiness_checklist_fingerprint_supplied: true" in text_checklist_check.stdout,
        text_checklist_check.stdout,
    )
    require(
        "readiness_checklist_consistency_check_passed: true" in text_checklist_check.stdout,
        text_checklist_check.stdout,
    )
    text_release_summary = run([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "operator_approval_record",
        "--release-gate-summary",
    ])
    require(text_release_summary.returncode == 0, "text release gate summary should pass")
    require(
        "artifact_release_gate_summary_requested: true" in text_release_summary.stdout,
        text_release_summary.stdout,
    )
    require(
        "receipt_artifact_release_gate_status: denied" in text_release_summary.stdout,
        text_release_summary.stdout,
    )
    require(
        "receipt_artifact_release_gate_missing_count: 1" in text_release_summary.stdout,
        text_release_summary.stdout,
    )
    require(
        "artifact_release_gate_blocker[1]: operator_approval_record missing_artifact"
        in text_release_summary.stdout,
        text_release_summary.stdout,
    )
    text_release_summary_check = run([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "operator_approval_record",
        "--release-gate-summary-check",
        "--release-gate-summary-fingerprint",
        single_release_gate_summary_fingerprint,
    ])
    require(text_release_summary_check.returncode == 0, "text release gate summary check should pass")
    require(
        "artifact_release_gate_summary_check_requested: true" in text_release_summary_check.stdout,
        text_release_summary_check.stdout,
    )
    require(
        "release_gate_summary_fingerprint_supplied: true" in text_release_summary_check.stdout,
        text_release_summary_check.stdout,
    )
    require(
        "release_gate_summary_consistency_check_passed: true" in text_release_summary_check.stdout,
        text_release_summary_check.stdout,
    )
    text_evidence_status = run([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "public_route_behavior_test_report",
        "--evidence-package-status",
    ])
    require(text_evidence_status.returncode == 0, "text evidence package status should pass")
    require(
        "artifact_evidence_package_status_requested: true" in text_evidence_status.stdout,
        text_evidence_status.stdout,
    )
    require(
        "receipt_artifact_evidence_package_status: blocked_missing_receipt_artifacts"
        in text_evidence_status.stdout,
        text_evidence_status.stdout,
    )
    require(
        "receipt_artifact_evidence_package_missing_count: 1" in text_evidence_status.stdout,
        text_evidence_status.stdout,
    )
    require(
        "receipt_artifact_evidence_package_next_blocking_stage: "
        "artifact_content_and_receipt_hash_absent" in text_evidence_status.stdout,
        text_evidence_status.stdout,
    )
    require(
        "receipt_artifact_evidence_package_release_allowed: false"
        in text_evidence_status.stdout,
        text_evidence_status.stdout,
    )
    require(
        "artifact_evidence_package_status[1]: public_route_behavior_test_report "
        "artifact_content_and_receipt_hash_absent" in text_evidence_status.stdout,
        text_evidence_status.stdout,
    )
    require("receipt_intake_enabled: false" in text_evidence_status.stdout, text_evidence_status.stdout)
    require("release_allowed: false" in text_evidence_status.stdout, text_evidence_status.stdout)
    require("public_200_ok: false" in text_evidence_status.stdout, text_evidence_status.stdout)
    text_evidence_status_check = run([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "public_route_behavior_test_report",
        "--evidence-package-status-check",
        "--evidence-package-status-fingerprint",
        single_evidence_package_status_fingerprint,
    ])
    require(text_evidence_status_check.returncode == 0, "text evidence package status check should pass")
    require(
        "artifact_evidence_package_status_check_requested: true"
        in text_evidence_status_check.stdout,
        text_evidence_status_check.stdout,
    )
    require(
        "evidence_package_status_fingerprint_supplied: true"
        in text_evidence_status_check.stdout,
        text_evidence_status_check.stdout,
    )
    require(
        "evidence_package_status_consistency_check_passed: true"
        in text_evidence_status_check.stdout,
        text_evidence_status_check.stdout,
    )
    require("receipt_intake_enabled: false" in text_evidence_status_check.stdout, text_evidence_status_check.stdout)
    require("release_allowed: false" in text_evidence_status_check.stdout, text_evidence_status_check.stdout)
    require("public_200_ok: false" in text_evidence_status_check.stdout, text_evidence_status_check.stdout)
    text_transition_audit = run([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "public_redaction_audit_report",
        "--evidence-package-transition-audit",
    ])
    require(text_transition_audit.returncode == 0, "text evidence package transition audit should pass")
    require(
        "artifact_evidence_package_transition_audit_requested: true"
        in text_transition_audit.stdout,
        text_transition_audit.stdout,
    )
    require(
        "receipt_artifact_evidence_package_transition_audit_state: blocked"
        in text_transition_audit.stdout,
        text_transition_audit.stdout,
    )
    require(
        "receipt_artifact_evidence_package_transition_required_count: 1"
        in text_transition_audit.stdout,
        text_transition_audit.stdout,
    )
    require(
        "receipt_artifact_evidence_package_transition_next: "
        "artifact_content_and_receipt_hash_prepared_for_offline_review"
        in text_transition_audit.stdout,
        text_transition_audit.stdout,
    )
    require(
        "artifact_evidence_package_transition[1]: public_redaction_audit_report "
        "artifact_content_and_receipt_hash_absent -> "
        "artifact_content_and_receipt_hash_prepared_for_offline_review"
        in text_transition_audit.stdout,
        text_transition_audit.stdout,
    )
    require("receipt_intake_enabled: false" in text_transition_audit.stdout, text_transition_audit.stdout)
    require("release_allowed: false" in text_transition_audit.stdout, text_transition_audit.stdout)
    require("public_200_ok: false" in text_transition_audit.stdout, text_transition_audit.stdout)
    text_transition_audit_check = run([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "public_redaction_audit_report",
        "--evidence-package-transition-audit-check",
        "--evidence-package-transition-audit-fingerprint",
        single_transition_audit_fingerprint,
    ])
    require(text_transition_audit_check.returncode == 0, "text transition audit check should pass")
    require(
        "artifact_evidence_package_transition_audit_check_requested: true"
        in text_transition_audit_check.stdout,
        text_transition_audit_check.stdout,
    )
    require(
        "evidence_package_transition_audit_fingerprint_supplied: true"
        in text_transition_audit_check.stdout,
        text_transition_audit_check.stdout,
    )
    require(
        "evidence_package_transition_audit_consistency_check_passed: true"
        in text_transition_audit_check.stdout,
        text_transition_audit_check.stdout,
    )
    require("receipt_intake_enabled: false" in text_transition_audit_check.stdout, text_transition_audit_check.stdout)
    require("release_allowed: false" in text_transition_audit_check.stdout, text_transition_audit_check.stdout)
    require("public_200_ok: false" in text_transition_audit_check.stdout, text_transition_audit_check.stdout)
    text_transition_sequence_guard = run([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "operator_approval_record",
        "--evidence-package-transition-sequence-guard",
    ])
    require(
        text_transition_sequence_guard.returncode == 0,
        "text transition sequence guard should pass",
    )
    require(
        "artifact_evidence_package_transition_sequence_guard_requested: true"
        in text_transition_sequence_guard.stdout,
        text_transition_sequence_guard.stdout,
    )
    require(
        "receipt_artifact_evidence_package_transition_sequence_guard_state: blocked"
        in text_transition_sequence_guard.stdout,
        text_transition_sequence_guard.stdout,
    )
    require(
        "receipt_artifact_evidence_package_transition_sequence_guard_allowed_step_count: 7"
        in text_transition_sequence_guard.stdout,
        text_transition_sequence_guard.stdout,
    )
    require(
        "receipt_artifact_evidence_package_transition_sequence_guard_first_blocking_step: "
        "prepare_artifact_content_and_receipt_hashes_offline"
        in text_transition_sequence_guard.stdout,
        text_transition_sequence_guard.stdout,
    )
    require(
        "artifact_evidence_package_transition_sequence_step[1]: "
        "prepare_artifact_content_and_receipt_hashes_offline blocked"
        in text_transition_sequence_guard.stdout,
        text_transition_sequence_guard.stdout,
    )
    require(
        "artifact_evidence_package_transition_sequence_step[7]: "
        "record_release_gate_summary_rerun_offline pending"
        in text_transition_sequence_guard.stdout,
        text_transition_sequence_guard.stdout,
    )
    require(
        "artifact_evidence_package_transition_sequence_guard[1]: operator_approval_record "
        "first_blocking_step=prepare_artifact_content_and_receipt_hashes_offline"
        in text_transition_sequence_guard.stdout,
        text_transition_sequence_guard.stdout,
    )
    require(
        "receipt_artifact_evidence_package_transition_sequence_guard_release_allowed: false"
        in text_transition_sequence_guard.stdout,
        text_transition_sequence_guard.stdout,
    )
    require("receipt_intake_enabled: false" in text_transition_sequence_guard.stdout, text_transition_sequence_guard.stdout)
    require("release_allowed: false" in text_transition_sequence_guard.stdout, text_transition_sequence_guard.stdout)
    require("public_200_ok: false" in text_transition_sequence_guard.stdout, text_transition_sequence_guard.stdout)
    text_transition_sequence_guard_check = run([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "operator_approval_record",
        "--evidence-package-transition-sequence-guard-check",
        "--evidence-package-transition-sequence-guard-fingerprint",
        single_transition_sequence_guard_fingerprint,
    ])
    require(
        text_transition_sequence_guard_check.returncode == 0,
        "text transition sequence guard check should pass",
    )
    require(
        "artifact_evidence_package_transition_sequence_guard_check_requested: true"
        in text_transition_sequence_guard_check.stdout,
        text_transition_sequence_guard_check.stdout,
    )
    require(
        "evidence_package_transition_sequence_guard_fingerprint_supplied: true"
        in text_transition_sequence_guard_check.stdout,
        text_transition_sequence_guard_check.stdout,
    )
    require(
        "evidence_package_transition_sequence_guard_consistency_check_passed: true"
        in text_transition_sequence_guard_check.stdout,
        text_transition_sequence_guard_check.stdout,
    )
    require("receipt_intake_enabled: false" in text_transition_sequence_guard_check.stdout, text_transition_sequence_guard_check.stdout)
    require("release_allowed: false" in text_transition_sequence_guard_check.stdout, text_transition_sequence_guard_check.stdout)
    require("public_200_ok: false" in text_transition_sequence_guard_check.stdout, text_transition_sequence_guard_check.stdout)
    text_transition_first_step_handoff = run([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "operator_approval_record",
        "--evidence-package-transition-first-step-handoff",
    ])
    require(
        text_transition_first_step_handoff.returncode == 0,
        "text transition first-step handoff should pass",
    )
    require(
        "artifact_evidence_package_transition_first_step_handoff_requested: true"
        in text_transition_first_step_handoff.stdout,
        text_transition_first_step_handoff.stdout,
    )
    require(
        "receipt_artifact_evidence_package_transition_first_step_handoff_state: blocked"
        in text_transition_first_step_handoff.stdout,
        text_transition_first_step_handoff.stdout,
    )
    require(
        "receipt_artifact_evidence_package_transition_first_step_handoff_required_item_count: 6"
        in text_transition_first_step_handoff.stdout,
        text_transition_first_step_handoff.stdout,
    )
    require(
        "receipt_artifact_evidence_package_transition_first_step_handoff_missing_item_count: 6"
        in text_transition_first_step_handoff.stdout,
        text_transition_first_step_handoff.stdout,
    )
    require(
        "receipt_artifact_evidence_package_transition_first_step_handoff_step: "
        "prepare_artifact_content_and_receipt_hashes_offline"
        in text_transition_first_step_handoff.stdout,
        text_transition_first_step_handoff.stdout,
    )
    require(
        "artifact_evidence_package_transition_first_step_handoff_item[1]: "
        "artifact_type_named missing"
        in text_transition_first_step_handoff.stdout,
        text_transition_first_step_handoff.stdout,
    )
    require(
        "artifact_evidence_package_transition_first_step_handoff[1]: "
        "operator_approval_record handoff_ready=false"
        in text_transition_first_step_handoff.stdout,
        text_transition_first_step_handoff.stdout,
    )
    require(
        "receipt_artifact_evidence_package_transition_first_step_handoff_release_allowed: false"
        in text_transition_first_step_handoff.stdout,
        text_transition_first_step_handoff.stdout,
    )
    require("receipt_intake_enabled: false" in text_transition_first_step_handoff.stdout, text_transition_first_step_handoff.stdout)
    require("release_allowed: false" in text_transition_first_step_handoff.stdout, text_transition_first_step_handoff.stdout)
    require("public_200_ok: false" in text_transition_first_step_handoff.stdout, text_transition_first_step_handoff.stdout)
    text_transition_first_step_handoff_check = run([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "operator_approval_record",
        "--evidence-package-transition-first-step-handoff-check",
        "--evidence-package-transition-first-step-handoff-fingerprint",
        single_transition_first_step_handoff_fingerprint,
    ])
    require(
        text_transition_first_step_handoff_check.returncode == 0,
        "text transition first-step handoff check should pass",
    )
    require(
        "artifact_evidence_package_transition_first_step_handoff_check_requested: true"
        in text_transition_first_step_handoff_check.stdout,
        text_transition_first_step_handoff_check.stdout,
    )
    require(
        "evidence_package_transition_first_step_handoff_fingerprint_supplied: true"
        in text_transition_first_step_handoff_check.stdout,
        text_transition_first_step_handoff_check.stdout,
    )
    require(
        "evidence_package_transition_first_step_handoff_consistency_check_passed: true"
        in text_transition_first_step_handoff_check.stdout,
        text_transition_first_step_handoff_check.stdout,
    )
    require("receipt_intake_enabled: false" in text_transition_first_step_handoff_check.stdout, text_transition_first_step_handoff_check.stdout)
    require("release_allowed: false" in text_transition_first_step_handoff_check.stdout, text_transition_first_step_handoff_check.stdout)
    require("public_200_ok: false" in text_transition_first_step_handoff_check.stdout, text_transition_first_step_handoff_check.stdout)

    text_transition_second_step_truth_validation = run([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "operator_approval_record",
        "--evidence-package-transition-second-step-truth-validation",
    ])
    require(
        text_transition_second_step_truth_validation.returncode == 0,
        "text transition second-step truth-validation should pass",
    )
    require(
        "artifact_evidence_package_transition_second_step_truth_validation_requested: true"
        in text_transition_second_step_truth_validation.stdout,
        text_transition_second_step_truth_validation.stdout,
    )
    require(
        "receipt_artifact_evidence_package_transition_second_step_truth_validation_state: blocked"
        in text_transition_second_step_truth_validation.stdout,
        text_transition_second_step_truth_validation.stdout,
    )
    require(
        "receipt_artifact_evidence_package_transition_second_step_truth_validation_required_item_count: 6"
        in text_transition_second_step_truth_validation.stdout,
        text_transition_second_step_truth_validation.stdout,
    )
    require(
        "receipt_artifact_evidence_package_transition_second_step_truth_validation_missing_item_count: 6"
        in text_transition_second_step_truth_validation.stdout,
        text_transition_second_step_truth_validation.stdout,
    )
    require(
        "receipt_artifact_evidence_package_transition_second_step_truth_validation_step: "
        "perform_content_truth_validation_offline"
        in text_transition_second_step_truth_validation.stdout,
        text_transition_second_step_truth_validation.stdout,
    )
    require(
        "artifact_evidence_package_transition_second_step_truth_validation_item[1]: "
        "first_step_handoff_complete_marker missing"
        in text_transition_second_step_truth_validation.stdout,
        text_transition_second_step_truth_validation.stdout,
    )
    require(
        "artifact_evidence_package_transition_second_step_truth_validation[1]: "
        "operator_approval_record truth_validation_ready=false"
        in text_transition_second_step_truth_validation.stdout,
        text_transition_second_step_truth_validation.stdout,
    )
    require(
        "receipt_artifact_evidence_package_transition_second_step_truth_validation_release_allowed: false"
        in text_transition_second_step_truth_validation.stdout,
        text_transition_second_step_truth_validation.stdout,
    )
    require("receipt_intake_enabled: false" in text_transition_second_step_truth_validation.stdout, text_transition_second_step_truth_validation.stdout)
    require("release_allowed: false" in text_transition_second_step_truth_validation.stdout, text_transition_second_step_truth_validation.stdout)
    require("public_200_ok: false" in text_transition_second_step_truth_validation.stdout, text_transition_second_step_truth_validation.stdout)

    text_transition_second_step_truth_validation_check = run([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "operator_approval_record",
        "--evidence-package-transition-second-step-truth-validation-check",
        "--evidence-package-transition-second-step-truth-validation-fingerprint",
        single_transition_second_step_truth_validation_fingerprint,
    ])
    require(
        text_transition_second_step_truth_validation_check.returncode == 0,
        "text transition second-step truth-validation check should pass",
    )
    require(
        "artifact_evidence_package_transition_second_step_truth_validation_check_requested: true"
        in text_transition_second_step_truth_validation_check.stdout,
        text_transition_second_step_truth_validation_check.stdout,
    )
    require(
        "evidence_package_transition_second_step_truth_validation_fingerprint_supplied: true"
        in text_transition_second_step_truth_validation_check.stdout,
        text_transition_second_step_truth_validation_check.stdout,
    )
    require(
        "evidence_package_transition_second_step_truth_validation_consistency_check_passed: true"
        in text_transition_second_step_truth_validation_check.stdout,
        text_transition_second_step_truth_validation_check.stdout,
    )
    require("receipt_intake_enabled: false" in text_transition_second_step_truth_validation_check.stdout, text_transition_second_step_truth_validation_check.stdout)
    require("release_allowed: false" in text_transition_second_step_truth_validation_check.stdout, text_transition_second_step_truth_validation_check.stdout)
    require("public_200_ok: false" in text_transition_second_step_truth_validation_check.stdout, text_transition_second_step_truth_validation_check.stdout)

    text_transition_third_step_acceptance = run([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "operator_approval_record",
        "--evidence-package-transition-third-step-acceptance",
    ])
    require(
        text_transition_third_step_acceptance.returncode == 0,
        "text transition third-step acceptance should pass",
    )
    require(
        "artifact_evidence_package_transition_third_step_acceptance_requested: true"
        in text_transition_third_step_acceptance.stdout,
        text_transition_third_step_acceptance.stdout,
    )
    require(
        "receipt_artifact_evidence_package_transition_third_step_acceptance_state: blocked"
        in text_transition_third_step_acceptance.stdout,
        text_transition_third_step_acceptance.stdout,
    )
    require(
        "receipt_artifact_evidence_package_transition_third_step_acceptance_required_item_count: 6"
        in text_transition_third_step_acceptance.stdout,
        text_transition_third_step_acceptance.stdout,
    )
    require(
        "receipt_artifact_evidence_package_transition_third_step_acceptance_missing_item_count: 6"
        in text_transition_third_step_acceptance.stdout,
        text_transition_third_step_acceptance.stdout,
    )
    require(
        "receipt_artifact_evidence_package_transition_third_step_acceptance_step: "
        "record_operator_acceptance_offline"
        in text_transition_third_step_acceptance.stdout,
        text_transition_third_step_acceptance.stdout,
    )
    require(
        "artifact_evidence_package_transition_third_step_acceptance_item[1]: "
        "second_step_truth_validation_complete_marker missing"
        in text_transition_third_step_acceptance.stdout,
        text_transition_third_step_acceptance.stdout,
    )
    require(
        "artifact_evidence_package_transition_third_step_acceptance[1]: "
        "operator_approval_record acceptance_ready=false"
        in text_transition_third_step_acceptance.stdout,
        text_transition_third_step_acceptance.stdout,
    )
    require(
        "receipt_artifact_evidence_package_transition_third_step_acceptance_release_allowed: false"
        in text_transition_third_step_acceptance.stdout,
        text_transition_third_step_acceptance.stdout,
    )
    require("receipt_intake_enabled: false" in text_transition_third_step_acceptance.stdout, text_transition_third_step_acceptance.stdout)
    require("release_allowed: false" in text_transition_third_step_acceptance.stdout, text_transition_third_step_acceptance.stdout)
    require("public_200_ok: false" in text_transition_third_step_acceptance.stdout, text_transition_third_step_acceptance.stdout)

    text_transition_third_step_acceptance_check = run([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "operator_approval_record",
        "--evidence-package-transition-third-step-acceptance-check",
        "--evidence-package-transition-third-step-acceptance-fingerprint",
        single_transition_third_step_acceptance_fingerprint,
    ])
    require(
        text_transition_third_step_acceptance_check.returncode == 0,
        "text transition third-step acceptance check should pass",
    )
    require(
        "artifact_evidence_package_transition_third_step_acceptance_check_requested: true"
        in text_transition_third_step_acceptance_check.stdout,
        text_transition_third_step_acceptance_check.stdout,
    )
    require(
        "evidence_package_transition_third_step_acceptance_fingerprint_supplied: true"
        in text_transition_third_step_acceptance_check.stdout,
        text_transition_third_step_acceptance_check.stdout,
    )
    require(
        "evidence_package_transition_third_step_acceptance_consistency_check_passed: true"
        in text_transition_third_step_acceptance_check.stdout,
        text_transition_third_step_acceptance_check.stdout,
    )
    require("receipt_intake_enabled: false" in text_transition_third_step_acceptance_check.stdout, text_transition_third_step_acceptance_check.stdout)
    require("release_allowed: false" in text_transition_third_step_acceptance_check.stdout, text_transition_third_step_acceptance_check.stdout)
    require("public_200_ok: false" in text_transition_third_step_acceptance_check.stdout, text_transition_third_step_acceptance_check.stdout)

    text_transition_fourth_step_approval = run([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "operator_approval_record",
        "--evidence-package-transition-fourth-step-approval",
    ])
    require(
        text_transition_fourth_step_approval.returncode == 0,
        "text transition fourth-step approval should pass",
    )
    require(
        "artifact_evidence_package_transition_fourth_step_approval_requested: true"
        in text_transition_fourth_step_approval.stdout,
        text_transition_fourth_step_approval.stdout,
    )
    require(
        "receipt_artifact_evidence_package_transition_fourth_step_approval_state: blocked"
        in text_transition_fourth_step_approval.stdout,
        text_transition_fourth_step_approval.stdout,
    )
    require(
        "receipt_artifact_evidence_package_transition_fourth_step_approval_required_item_count: 6"
        in text_transition_fourth_step_approval.stdout,
        text_transition_fourth_step_approval.stdout,
    )
    require(
        "receipt_artifact_evidence_package_transition_fourth_step_approval_missing_item_count: 6"
        in text_transition_fourth_step_approval.stdout,
        text_transition_fourth_step_approval.stdout,
    )
    require(
        "receipt_artifact_evidence_package_transition_fourth_step_approval_step: "
        "record_operator_approval_offline"
        in text_transition_fourth_step_approval.stdout,
        text_transition_fourth_step_approval.stdout,
    )
    require(
        "artifact_evidence_package_transition_fourth_step_approval_item[1]: "
        "third_step_acceptance_complete_marker missing"
        in text_transition_fourth_step_approval.stdout,
        text_transition_fourth_step_approval.stdout,
    )
    require(
        "artifact_evidence_package_transition_fourth_step_approval[1]: "
        "operator_approval_record approval_ready=false"
        in text_transition_fourth_step_approval.stdout,
        text_transition_fourth_step_approval.stdout,
    )
    require(
        "receipt_artifact_evidence_package_transition_fourth_step_approval_release_allowed: false"
        in text_transition_fourth_step_approval.stdout,
        text_transition_fourth_step_approval.stdout,
    )
    require("receipt_intake_enabled: false" in text_transition_fourth_step_approval.stdout, text_transition_fourth_step_approval.stdout)
    require("release_allowed: false" in text_transition_fourth_step_approval.stdout, text_transition_fourth_step_approval.stdout)
    require("public_200_ok: false" in text_transition_fourth_step_approval.stdout, text_transition_fourth_step_approval.stdout)

    text_transition_fourth_step_approval_check = run([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "operator_approval_record",
        "--evidence-package-transition-fourth-step-approval-check",
        "--evidence-package-transition-fourth-step-approval-fingerprint",
        single_transition_fourth_step_approval_fingerprint,
    ])
    require(
        text_transition_fourth_step_approval_check.returncode == 0,
        "text transition fourth-step approval check should pass",
    )
    require(
        "artifact_evidence_package_transition_fourth_step_approval_check_requested: true"
        in text_transition_fourth_step_approval_check.stdout,
        text_transition_fourth_step_approval_check.stdout,
    )
    require(
        "evidence_package_transition_fourth_step_approval_fingerprint_supplied: true"
        in text_transition_fourth_step_approval_check.stdout,
        text_transition_fourth_step_approval_check.stdout,
    )
    require(
        "evidence_package_transition_fourth_step_approval_consistency_check_passed: true"
        in text_transition_fourth_step_approval_check.stdout,
        text_transition_fourth_step_approval_check.stdout,
    )
    require("receipt_intake_enabled: false" in text_transition_fourth_step_approval_check.stdout, text_transition_fourth_step_approval_check.stdout)
    require("release_allowed: false" in text_transition_fourth_step_approval_check.stdout, text_transition_fourth_step_approval_check.stdout)
    require("public_200_ok: false" in text_transition_fourth_step_approval_check.stdout, text_transition_fourth_step_approval_check.stdout)

    text_transition_fifth_step_persistence = run([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "operator_approval_record",
        "--evidence-package-transition-fifth-step-persistence",
    ])
    require(
        text_transition_fifth_step_persistence.returncode == 0,
        "text transition fifth-step persistence should pass",
    )
    require(
        "artifact_evidence_package_transition_fifth_step_persistence_requested: true"
        in text_transition_fifth_step_persistence.stdout,
        text_transition_fifth_step_persistence.stdout,
    )
    require(
        "receipt_artifact_evidence_package_transition_fifth_step_persistence_state: blocked"
        in text_transition_fifth_step_persistence.stdout,
        text_transition_fifth_step_persistence.stdout,
    )
    require(
        "receipt_artifact_evidence_package_transition_fifth_step_persistence_required_item_count: 6"
        in text_transition_fifth_step_persistence.stdout,
        text_transition_fifth_step_persistence.stdout,
    )
    require(
        "receipt_artifact_evidence_package_transition_fifth_step_persistence_missing_item_count: 6"
        in text_transition_fifth_step_persistence.stdout,
        text_transition_fifth_step_persistence.stdout,
    )
    require(
        "receipt_artifact_evidence_package_transition_fifth_step_persistence_step: "
        "persist_approved_receipt_package_offline"
        in text_transition_fifth_step_persistence.stdout,
        text_transition_fifth_step_persistence.stdout,
    )
    require(
        "artifact_evidence_package_transition_fifth_step_persistence_item[1]: "
        "fourth_step_approval_complete_marker missing"
        in text_transition_fifth_step_persistence.stdout,
        text_transition_fifth_step_persistence.stdout,
    )
    require(
        "artifact_evidence_package_transition_fifth_step_persistence[1]: "
        "operator_approval_record persistence_ready=false"
        in text_transition_fifth_step_persistence.stdout,
        text_transition_fifth_step_persistence.stdout,
    )
    require(
        "receipt_artifact_evidence_package_transition_fifth_step_persistence_release_allowed: false"
        in text_transition_fifth_step_persistence.stdout,
        text_transition_fifth_step_persistence.stdout,
    )
    require("receipt_intake_enabled: false" in text_transition_fifth_step_persistence.stdout, text_transition_fifth_step_persistence.stdout)
    require("release_allowed: false" in text_transition_fifth_step_persistence.stdout, text_transition_fifth_step_persistence.stdout)
    require("public_200_ok: false" in text_transition_fifth_step_persistence.stdout, text_transition_fifth_step_persistence.stdout)

    text_transition_fifth_step_persistence_check = run([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "operator_approval_record",
        "--evidence-package-transition-fifth-step-persistence-check",
        "--evidence-package-transition-fifth-step-persistence-fingerprint",
        single_transition_fifth_step_persistence_fingerprint,
    ])
    require(
        text_transition_fifth_step_persistence_check.returncode == 0,
        "text transition fifth-step persistence check should pass",
    )
    require(
        "artifact_evidence_package_transition_fifth_step_persistence_check_requested: true"
        in text_transition_fifth_step_persistence_check.stdout,
        text_transition_fifth_step_persistence_check.stdout,
    )
    require(
        "evidence_package_transition_fifth_step_persistence_fingerprint_supplied: true"
        in text_transition_fifth_step_persistence_check.stdout,
        text_transition_fifth_step_persistence_check.stdout,
    )
    require(
        "evidence_package_transition_fifth_step_persistence_consistency_check_passed: true"
        in text_transition_fifth_step_persistence_check.stdout,
        text_transition_fifth_step_persistence_check.stdout,
    )
    require("receipt_intake_enabled: false" in text_transition_fifth_step_persistence_check.stdout, text_transition_fifth_step_persistence_check.stdout)
    require("release_allowed: false" in text_transition_fifth_step_persistence_check.stdout, text_transition_fifth_step_persistence_check.stdout)
    require("public_200_ok: false" in text_transition_fifth_step_persistence_check.stdout, text_transition_fifth_step_persistence_check.stdout)

    text_transition_sixth_step_release_gate_rerun = run([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "operator_approval_record",
        "--evidence-package-transition-sixth-step-release-gate-rerun",
    ])
    require(
        text_transition_sixth_step_release_gate_rerun.returncode == 0,
        "text transition sixth-step release gate rerun should pass",
    )
    require(
        "artifact_evidence_package_transition_sixth_step_release_gate_rerun_requested: true"
        in text_transition_sixth_step_release_gate_rerun.stdout,
        text_transition_sixth_step_release_gate_rerun.stdout,
    )
    require(
        "receipt_artifact_evidence_package_transition_sixth_step_release_gate_rerun_state: blocked"
        in text_transition_sixth_step_release_gate_rerun.stdout,
        text_transition_sixth_step_release_gate_rerun.stdout,
    )
    require(
        "receipt_artifact_evidence_package_transition_sixth_step_release_gate_rerun_required_item_count: 6"
        in text_transition_sixth_step_release_gate_rerun.stdout,
        text_transition_sixth_step_release_gate_rerun.stdout,
    )
    require(
        "receipt_artifact_evidence_package_transition_sixth_step_release_gate_rerun_missing_item_count: 6"
        in text_transition_sixth_step_release_gate_rerun.stdout,
        text_transition_sixth_step_release_gate_rerun.stdout,
    )
    require(
        "receipt_artifact_evidence_package_transition_sixth_step_release_gate_rerun_step: "
        "rerun_release_gate_summary_offline"
        in text_transition_sixth_step_release_gate_rerun.stdout,
        text_transition_sixth_step_release_gate_rerun.stdout,
    )
    require(
        "artifact_evidence_package_transition_sixth_step_release_gate_rerun_item[1]: "
        "fifth_step_persistence_complete_marker missing"
        in text_transition_sixth_step_release_gate_rerun.stdout,
        text_transition_sixth_step_release_gate_rerun.stdout,
    )
    require(
        "artifact_evidence_package_transition_sixth_step_release_gate_rerun[1]: "
        "operator_approval_record release_gate_rerun_ready=false"
        in text_transition_sixth_step_release_gate_rerun.stdout,
        text_transition_sixth_step_release_gate_rerun.stdout,
    )
    require(
        "receipt_artifact_evidence_package_transition_sixth_step_release_gate_rerun_release_allowed: false"
        in text_transition_sixth_step_release_gate_rerun.stdout,
        text_transition_sixth_step_release_gate_rerun.stdout,
    )
    require("receipt_intake_enabled: false" in text_transition_sixth_step_release_gate_rerun.stdout, text_transition_sixth_step_release_gate_rerun.stdout)
    require("release_allowed: false" in text_transition_sixth_step_release_gate_rerun.stdout, text_transition_sixth_step_release_gate_rerun.stdout)
    require("public_200_ok: false" in text_transition_sixth_step_release_gate_rerun.stdout, text_transition_sixth_step_release_gate_rerun.stdout)

    text_transition_sixth_step_release_gate_rerun_check = run([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "operator_approval_record",
        "--evidence-package-transition-sixth-step-release-gate-rerun-check",
        "--evidence-package-transition-sixth-step-release-gate-rerun-fingerprint",
        single_transition_sixth_step_release_gate_rerun_fingerprint,
    ])
    require(
        text_transition_sixth_step_release_gate_rerun_check.returncode == 0,
        "text transition sixth-step release gate rerun check should pass",
    )
    require(
        "artifact_evidence_package_transition_sixth_step_release_gate_rerun_check_requested: true"
        in text_transition_sixth_step_release_gate_rerun_check.stdout,
        text_transition_sixth_step_release_gate_rerun_check.stdout,
    )
    require(
        "evidence_package_transition_sixth_step_release_gate_rerun_fingerprint_supplied: true"
        in text_transition_sixth_step_release_gate_rerun_check.stdout,
        text_transition_sixth_step_release_gate_rerun_check.stdout,
    )
    require(
        "evidence_package_transition_sixth_step_release_gate_rerun_consistency_check_passed: true"
        in text_transition_sixth_step_release_gate_rerun_check.stdout,
        text_transition_sixth_step_release_gate_rerun_check.stdout,
    )
    require("receipt_intake_enabled: false" in text_transition_sixth_step_release_gate_rerun_check.stdout, text_transition_sixth_step_release_gate_rerun_check.stdout)
    require("release_allowed: false" in text_transition_sixth_step_release_gate_rerun_check.stdout, text_transition_sixth_step_release_gate_rerun_check.stdout)
    require("public_200_ok: false" in text_transition_sixth_step_release_gate_rerun_check.stdout, text_transition_sixth_step_release_gate_rerun_check.stdout)

    text_transition_seventh_step_release_gate_rerun_record = run([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "operator_approval_record",
        "--evidence-package-transition-seventh-step-release-gate-rerun-record",
    ])
    require(
        text_transition_seventh_step_release_gate_rerun_record.returncode == 0,
        "text transition seventh-step release gate rerun record should pass",
    )
    require(
        "artifact_evidence_package_transition_seventh_step_release_gate_rerun_record_requested: true"
        in text_transition_seventh_step_release_gate_rerun_record.stdout,
        text_transition_seventh_step_release_gate_rerun_record.stdout,
    )
    require(
        "receipt_artifact_evidence_package_transition_seventh_step_release_gate_rerun_record_state: blocked"
        in text_transition_seventh_step_release_gate_rerun_record.stdout,
        text_transition_seventh_step_release_gate_rerun_record.stdout,
    )
    require(
        "receipt_artifact_evidence_package_transition_seventh_step_release_gate_rerun_record_required_item_count: 6"
        in text_transition_seventh_step_release_gate_rerun_record.stdout,
        text_transition_seventh_step_release_gate_rerun_record.stdout,
    )
    require(
        "receipt_artifact_evidence_package_transition_seventh_step_release_gate_rerun_record_missing_item_count: 6"
        in text_transition_seventh_step_release_gate_rerun_record.stdout,
        text_transition_seventh_step_release_gate_rerun_record.stdout,
    )
    require(
        "receipt_artifact_evidence_package_transition_seventh_step_release_gate_rerun_record_step: "
        "record_release_gate_summary_rerun_offline"
        in text_transition_seventh_step_release_gate_rerun_record.stdout,
        text_transition_seventh_step_release_gate_rerun_record.stdout,
    )
    require(
        "artifact_evidence_package_transition_seventh_step_release_gate_rerun_record_item[1]: "
        "sixth_step_release_gate_rerun_complete_marker missing"
        in text_transition_seventh_step_release_gate_rerun_record.stdout,
        text_transition_seventh_step_release_gate_rerun_record.stdout,
    )
    require(
        "artifact_evidence_package_transition_seventh_step_release_gate_rerun_record[1]: "
        "operator_approval_record release_gate_rerun_record_ready=false"
        in text_transition_seventh_step_release_gate_rerun_record.stdout,
        text_transition_seventh_step_release_gate_rerun_record.stdout,
    )
    require(
        "receipt_artifact_evidence_package_transition_seventh_step_release_gate_rerun_record_release_allowed: false"
        in text_transition_seventh_step_release_gate_rerun_record.stdout,
        text_transition_seventh_step_release_gate_rerun_record.stdout,
    )
    require("receipt_intake_enabled: false" in text_transition_seventh_step_release_gate_rerun_record.stdout, text_transition_seventh_step_release_gate_rerun_record.stdout)
    require("release_allowed: false" in text_transition_seventh_step_release_gate_rerun_record.stdout, text_transition_seventh_step_release_gate_rerun_record.stdout)
    require("public_200_ok: false" in text_transition_seventh_step_release_gate_rerun_record.stdout, text_transition_seventh_step_release_gate_rerun_record.stdout)

    text_transition_seventh_step_release_gate_rerun_record_check = run([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "operator_approval_record",
        "--evidence-package-transition-seventh-step-release-gate-rerun-record-check",
        "--evidence-package-transition-seventh-step-release-gate-rerun-record-fingerprint",
        single_transition_seventh_step_release_gate_rerun_record_fingerprint,
    ])
    require(
        text_transition_seventh_step_release_gate_rerun_record_check.returncode == 0,
        "text transition seventh-step release gate rerun record check should pass",
    )
    require(
        "artifact_evidence_package_transition_seventh_step_release_gate_rerun_record_check_requested: true"
        in text_transition_seventh_step_release_gate_rerun_record_check.stdout,
        text_transition_seventh_step_release_gate_rerun_record_check.stdout,
    )
    require(
        "evidence_package_transition_seventh_step_release_gate_rerun_record_fingerprint_supplied: true"
        in text_transition_seventh_step_release_gate_rerun_record_check.stdout,
        text_transition_seventh_step_release_gate_rerun_record_check.stdout,
    )
    require(
        "evidence_package_transition_seventh_step_release_gate_rerun_record_consistency_check_passed: true"
        in text_transition_seventh_step_release_gate_rerun_record_check.stdout,
        text_transition_seventh_step_release_gate_rerun_record_check.stdout,
    )
    require("receipt_intake_enabled: false" in text_transition_seventh_step_release_gate_rerun_record_check.stdout, text_transition_seventh_step_release_gate_rerun_record_check.stdout)
    require("release_allowed: false" in text_transition_seventh_step_release_gate_rerun_record_check.stdout, text_transition_seventh_step_release_gate_rerun_record_check.stdout)
    require("public_200_ok: false" in text_transition_seventh_step_release_gate_rerun_record_check.stdout, text_transition_seventh_step_release_gate_rerun_record_check.stdout)

    text_release_readiness = run([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "operator_approval_record",
        "--evidence-package-release-readiness",
    ])
    require(
        text_release_readiness.returncode == 0,
        "text evidence package release readiness should pass",
    )
    require(
        "artifact_evidence_package_release_readiness_requested: true"
        in text_release_readiness.stdout,
        text_release_readiness.stdout,
    )
    require(
        "receipt_artifact_evidence_package_release_readiness: denied"
        in text_release_readiness.stdout,
        text_release_readiness.stdout,
    )
    require(
        "receipt_artifact_evidence_package_release_readiness_required_count: 1"
        in text_release_readiness.stdout,
        text_release_readiness.stdout,
    )
    require(
        "receipt_artifact_evidence_package_release_decision: "
        "deny_public_openai_serving_release" in text_release_readiness.stdout,
        text_release_readiness.stdout,
    )
    require(
        "receipt_artifact_evidence_package_release_decision_reason: "
        "release_gate_rerun_record_not_completed" in text_release_readiness.stdout,
        text_release_readiness.stdout,
    )
    require(
        "artifact_evidence_package_release_readiness[1]: "
        "operator_approval_record release_blocking" in text_release_readiness.stdout,
        text_release_readiness.stdout,
    )
    require(
        "receipt_artifact_evidence_package_release_allowed: false"
        in text_release_readiness.stdout,
        text_release_readiness.stdout,
    )
    require("receipt_intake_enabled: false" in text_release_readiness.stdout, text_release_readiness.stdout)
    require("release_allowed: false" in text_release_readiness.stdout, text_release_readiness.stdout)
    require("public_200_ok: false" in text_release_readiness.stdout, text_release_readiness.stdout)

    text_release_readiness_check = run([
        str(cubulate),
        "public-200-receipt-artifact",
        "--artifact",
        "operator_approval_record",
        "--evidence-package-release-readiness-check",
        "--evidence-package-release-readiness-fingerprint",
        single_release_readiness_fingerprint,
    ])
    require(
        text_release_readiness_check.returncode == 0,
        "text evidence package release readiness check should pass",
    )
    require(
        "artifact_evidence_package_release_readiness_check_requested: true"
        in text_release_readiness_check.stdout,
        text_release_readiness_check.stdout,
    )
    require(
        "evidence_package_release_readiness_fingerprint_supplied: true"
        in text_release_readiness_check.stdout,
        text_release_readiness_check.stdout,
    )
    require(
        "evidence_package_release_readiness_consistency_check_passed: true"
        in text_release_readiness_check.stdout,
        text_release_readiness_check.stdout,
    )
    require("receipt_intake_enabled: false" in text_release_readiness_check.stdout, text_release_readiness_check.stdout)
    require("release_allowed: false" in text_release_readiness_check.stdout, text_release_readiness_check.stdout)
    require("public_200_ok: false" in text_release_readiness_check.stdout, text_release_readiness_check.stdout)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"public-200 receipt artifact smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
