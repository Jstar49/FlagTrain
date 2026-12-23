# Copyright 2026 FlagOS Contributors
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
"""MUSA ``deepspeed`` operators.

``mixed_moe_gemm`` disables software pipelining: the vendor llc crashes on the
scalar global-to-shared copy that ``num_stages=3`` lowers for 8-bit weights.

``loco_quantized_reduction`` is specialized for MTT S5000 with an unmasked,
16-byte-aligned vectorized fast path, 32-accumulator/thread tile and warp
choices, static unrolling of common tensor counts, a single cross-warp
statistics reduction in the multipass kernel, and a reverse second pass that
reuses cache-resident chunks.
"""
