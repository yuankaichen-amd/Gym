# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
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

"""Route OpenHands model requests to the per-request ``policy_base_url``.

nv-OpenHands calls the model through ``nemo_gym`` ``ServerClient`` (``openhands/agenthub/nemo_gym_client.py``),
which resolves a bare host and port of the configured model server and cannot carry a URL path such as a trainer's
per-rollout session prefix. Python loads this module at interpreter startup from the launcher-provided
``PYTHONPATH`` and patches ``ServerClient.request`` to send the model server's requests to
``NEMO_GYM_MODEL_SERVER_BASE_URL``. The base Miniforge interpreter has no ``nemo-gym`` installed and skips the patch.
"""

import os
from typing import Any


_MODEL_SERVER_NAME_ENV = "NEMO_GYM_MODEL_SERVER_NAME"
_MODEL_SERVER_BASE_URL_ENV = "NEMO_GYM_MODEL_SERVER_BASE_URL"


def _install_policy_route_patch() -> None:
    try:
        from nemo_gym.client import ServerClient, http_client
    except ModuleNotFoundError as error:
        if error.name == "nemo_gym":
            return
        if error.name != "nemo_gym.client":
            raise
        from nemo_gym import server_utils as http_client  # path before nemo_gym 0.8.0
        from nemo_gym.server_utils import ServerClient  # path before nemo_gym 0.8.0

    from pydantic import BaseModel

    if getattr(ServerClient.request, "_nemo_gym_policy_route_patch", False):
        return

    original_request = ServerClient.request

    async def request_with_policy_route(
        self: Any, server_name: str, url_path: str, method: str, **kwargs: Any
    ) -> Any:
        model_server_base_url = os.getenv(_MODEL_SERVER_BASE_URL_ENV)
        if not model_server_base_url or server_name != os.getenv(_MODEL_SERVER_NAME_ENV):
            return await original_request(self, server_name=server_name, url_path=url_path, method=method, **kwargs)

        if "json" in kwargs and isinstance(kwargs["json"], BaseModel):
            kwargs["json"] = kwargs["json"].model_dump(exclude_unset=True)

        return await http_client.request(
            method=method,
            url=f"{model_server_base_url.rstrip('/')}{url_path}",
            _internal=True,
            **kwargs,
        )

    request_with_policy_route._nemo_gym_policy_route_patch = True  # type: ignore[attr-defined]
    ServerClient.request = request_with_policy_route


_install_policy_route_patch()
