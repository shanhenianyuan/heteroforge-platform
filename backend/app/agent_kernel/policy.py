from __future__ import annotations

READ_ONLY = {"get_project_context", "search_project_source", "read_project_source_file", "list_hardware", "list_kernels", "get_findings", "get_profiler_summary", "get_task_status", "delegate_specialist", "run_specialist_team", "search_vendor_knowledge", "plan_engineering_workflow", "load_skill", "discover_skills", "search_agent_memory", "list_workspace_files", "read_workspace_file", "get_model_factory_campaign"}
APPROVAL_ACTIONS = {"create_workflow", "apply_code_change", "apply_code_change_batch", "queue_code_validation"}
CANDIDATE_MEMORY_WRITES = {"propose_agent_memory", "consolidate_agent_memory", "create_model_factory_campaign"}

class PolicyDenied(Exception): pass

def authorize(tool, args):
    if tool.name in READ_ONLY:
        return "allow"
    if tool.name in CANDIDATE_MEMORY_WRITES:
        return "allow_candidate_write"
    if tool.name in APPROVAL_ACTIONS or tool.approval_required or tool.side_effect:
        return "approval_required"
    raise PolicyDenied(f"Tool '{tool.name}' is not permitted by the active policy")
