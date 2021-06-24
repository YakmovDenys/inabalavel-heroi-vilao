from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

_glm_tokenizer = None
_GLM_MODEL_ID = "zai-org/GLM-5"


def _get_glm_tokenizer():
