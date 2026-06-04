from dataclasses import dataclass

from date_agent.domain.stages import RelationshipStage


@dataclass(frozen=True)
class Target:
    id: str
    alias: str
    source: str | None
    relationship_stage: RelationshipStage
    current_strategy: str | None
    status: str


@dataclass(frozen=True)
class EvidenceItem:
    id: int
    target_id: str | None
    source_type: str
    raw_content: str | None
    attachment_path: str | None
    caption: str | None
