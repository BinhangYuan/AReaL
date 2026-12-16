# SPDX-License-Identifier: Apache-2.0
"""Keep AReaL credentials out of Terminus-2 options and ATIF trajectories."""

from __future__ import annotations

from typing import Any

from harbor.agents.terminus_2.terminus_2 import Terminus2, Terminus2Options

from examples.harbor.camel_harbor_agent import resolve_ephemeral_credential


class ProxyTerminus2Options(Terminus2Options):
    credential_ref: str


class ProxyTerminus2(Terminus2):
    """Use Harbor's agent loop and inject the key only at client construction."""

    options_model = ProxyTerminus2Options
    options: ProxyTerminus2Options

    def _init_llm(self, *, llm_kwargs: dict[str, Any] | None, **kwargs: Any) -> Any:
        # Harbor 0.24–0.27 persists self.options.llm_kwargs on every turn.
        # Copy even on versions that pass that exact dictionary to _init_llm.
        client_options = dict(llm_kwargs or {})
        client_options["api_key"] = resolve_ephemeral_credential(
            self.options.credential_ref
        )
        return super()._init_llm(llm_kwargs=client_options, **kwargs)
