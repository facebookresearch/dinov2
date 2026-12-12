# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

import unittest

from dinov2.distributed import _parse_slurm_node_list


class SlurmNodeListTest(unittest.TestCase):
    def test_standalone_hosts(self):
        self.assertEqual(_parse_slurm_node_list("node01,node02"), ["node01", "node02"])

    def test_mixed_hosts_and_padded_ranges(self):
        self.assertEqual(
            _parse_slurm_node_list("head,node[0010-0011,0015],node2g0005,node3g0007"),
            ["head", "node0010", "node0011", "node0015", "node2g0005", "node3g0007"],
        )
