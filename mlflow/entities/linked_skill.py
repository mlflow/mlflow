from dataclasses import dataclass, field

from mlflow.protos.service_pb2 import LinkedSkill as ProtoLinkedSkill


@dataclass
class SkillObservation:
    """The span that recorded a skill activation or usage."""

    span_id: str
    role: str


@dataclass
class LinkedSkill:
    """A concrete skill version and the spans that observed it on one trace."""

    workspace: str
    organization: str
    name: str
    version: int
    observations: list[SkillObservation] = field(default_factory=list)

    def to_proto(self) -> ProtoLinkedSkill:
        return ProtoLinkedSkill(
            workspace=self.workspace,
            organization=self.organization,
            name=self.name,
            version=self.version,
            observations=[
                ProtoLinkedSkill.Observation(span_id=o.span_id, role=o.role)
                for o in self.observations
            ],
        )

    @classmethod
    def from_proto(cls, proto: ProtoLinkedSkill) -> "LinkedSkill":
        return cls(
            workspace=proto.workspace,
            organization=proto.organization,
            name=proto.name,
            version=proto.version,
            observations=[SkillObservation(o.span_id, o.role) for o in proto.observations],
        )
