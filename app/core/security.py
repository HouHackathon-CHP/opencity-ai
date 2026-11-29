# Copyright 2026 HouHackathon-CHP
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Security and gateway authentication dependencies."""

import hmac
from typing import Annotated

from fastapi import Header, HTTPException

from app.core.config import INTERNAL_SECRET


def internal_caller(
    x_internal_secret: Annotated[str | None, Header()] = None,
    x_dxos_tenant: Annotated[str | None, Header()] = None,
    x_dxos_user: Annotated[str | None, Header()] = None,
) -> str:
    """Validate internal microservice calls via shared HMAC secret if configured."""
    if INTERNAL_SECRET and (not x_internal_secret or not hmac.compare_digest(x_internal_secret, INTERNAL_SECRET)):
        raise HTTPException(status_code=403, detail="Gateway access required")
    return x_dxos_tenant or "default"
