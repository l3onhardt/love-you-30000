from enum import StrEnum


class RelationshipStage(StrEnum):
    UNKNOWN = "unknown"
    DISCOVERED = "discovered"
    OPENED = "opened"
    WARMING = "warming"
    FLIRTING = "flirting"
    INVITING = "inviting"
    DATED = "dated"
    COOLING = "cooling"
    CONFLICT = "conflict"
    REPAIRING = "repairing"
    RELATIONSHIP = "relationship"
    CLOSED = "closed"
