"""Country-agnostic socio-economic & safeguards adapter package for vcsfordmrv-playbook."""

from adapters.base import GlobalFallbackSocioAdapter, SocioSafeguardsAdapter

__all__ = ["SocioSafeguardsAdapter", "GlobalFallbackSocioAdapter"]
