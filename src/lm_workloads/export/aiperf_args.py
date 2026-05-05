"""WorkloadSpec → aiperf CLI args (1차 검증 경로).

aiperf 미지원 패턴:
  - arrival.kind ∈ {diurnal, replay} → NotImplementedError
  - 분포 family ≠ {normal, lognormal-fallback}는 mean/stddev로 reduce(경고)
"""

from __future__ import annotations

from math import ceil

from ..spec.workload_spec import WorkloadSpec
from .base import ConversionWarning, ExportResult, SpecExporter


class AiperfArgsExporter(SpecExporter):
    name = "aiperf"

    def __init__(self, *, base_url: str = "http://localhost:8000", endpoint_type: str = "chat") -> None:
        self.base_url = base_url
        self.endpoint_type = endpoint_type

    def export(self, spec: WorkloadSpec) -> ExportResult:
        warnings: list[ConversionWarning] = []
        arr = spec.traffic.arrival

        if arr.kind in {"diurnal", "replay"}:
            raise NotImplementedError(
                f"aiperf cannot reproduce arrival.kind={arr.kind}; "
                "use lmtune raw_openai runner instead"
            )

        p = spec.payload
        args: list[str] = [
            "aiperf", "profile",
            "--model", spec.meta.source_endpoint.model,
            "--url", self.base_url,
            "--endpoint-type", self.endpoint_type,
            "--streaming",
            "--synthetic-input-tokens-mean", str(int(p.input_tokens.mean or 1)),
            "--output-tokens-mean", str(int(p.output_tokens.mean or 1)),
            "--random-seed", str(arr.seed),
        ]
        if p.input_tokens.stddev:
            args += ["--synthetic-input-tokens-stddev", str(int(p.input_tokens.stddev))]
        if p.output_tokens.stddev:
            args += ["--output-tokens-stddev", str(int(p.output_tokens.stddev))]
        if p.shared_prefix_length + p.system_prompt_length:
            args += [
                "--num-prefix-prompts", "1",
                "--prefix-prompt-length", str(p.shared_prefix_length + p.system_prompt_length),
            ]

        if spec.turns is not None and spec.turns.turn_count.mean >= 2.0:
            # user_centric mode
            args += [
                "--conversation-num", "5",
                "--conversation-turn-mean", str(int(spec.turns.turn_count.mean)),
                "--conversation-turn-stddev", str(int(spec.turns.turn_count.stddev)),
                "--num-users", "1",
                "--user-centric-rate", f"{spec.traffic.qps.mean:.2f}",
            ]
            if spec.turns.inter_turn_delay_ms is not None:
                args += ["--session-turn-delay-mean", str(int(spec.turns.inter_turn_delay_ms.mean))]
        else:
            # concurrency mode (Little's Law)
            ttft_p50_s = (spec.slo.ttft_ms.p50 / 1000.0) if (spec.slo.ttft_ms and spec.slo.ttft_ms.p50) else 1.0
            concurrency = max(1, ceil(spec.traffic.qps.mean * ttft_p50_s))
            request_count = max(30, int(spec.traffic.qps.mean * 60))
            args += [
                "--concurrency", str(concurrency),
                "--request-count", str(request_count),
            ]

        if p.input_tokens.family not in {"normal", "lognormal"}:
            warnings.append(ConversionWarning(
                field="payload.input_tokens.family",
                reason=f"aiperf only supports normal-like; family={p.input_tokens.family} reduced to mean/stddev",
            ))

        text = " ".join(args)
        return ExportResult(text=text, payload=args, warnings=warnings)
