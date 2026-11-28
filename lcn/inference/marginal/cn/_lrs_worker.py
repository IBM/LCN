# coding=utf-8
# Copyright 2023-present the International Business Machines.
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

# Run pyAgrum's LRS vertex enumeration (CredalNet.intervalToCredal) in a FRESH
# process. aGrUM vendors the classic lrslib.c, whose file-scope globals are
# shared across calls: a second intervalToCredal in the same interpreter can
# hang. CredalNetworkVertices therefore runs every enumeration after the first
# one of a process through this worker (see vertices._enumerate_vertices).
#
#   python -m lcn.inference.marginal.cn._lrs_worker IN.json OUT.txt
#
# IN.json holds {"min": nodes, "max": nodes} (see bn_to_json); OUT.txt gets
# str(CredalNet) after intervalToCredal, which the parent parses exactly as it
# parses an in-process enumeration.

import json
import sys

import numpy as np
import pyagrum as gum


def bn_to_json(bn):
    """Exact description of a pyAgrum BayesNet: nodes in id order with their
    labels, CPT variable order (child first) and CPT values."""
    nodes = []
    for n in sorted(bn.nodes()):
        v = bn.variable(n)
        cpt = bn.cpt(n)
        nodes.append({
            "id": int(n), "name": v.name(),
            "labels": [v.label(i) for i in range(v.domainSize())],
            "parents": [cpt.variable(i).name() for i in range(1, cpt.nbrDim())],
            "values": [float(x) for x in cpt.toarray().ravel()]})
    return nodes


def bn_from_json(nodes, name="bn"):
    """Inverse of ``bn_to_json``: same ids, labels, CPT variable order and
    values (checked)."""
    bn = gum.BayesNet(name)
    for d in nodes:
        nid = bn.add(gum.LabelizedVariable(d["name"], d["name"], d["labels"]))
        if nid != d["id"]:
            raise RuntimeError(f"node id mismatch for {d['name']}")
    for d in nodes:
        for p in d["parents"]:
            bn.addArc(p, d["name"])
    for d in nodes:
        cpt = bn.cpt(d["name"])
        got = [cpt.variable(i).name() for i in range(1, cpt.nbrDim())]
        if got != d["parents"]:
            raise RuntimeError(f"CPT variable order mismatch for {d['name']}")
        shape = cpt.toarray().shape
        cpt.fillWith(list(np.asarray(d["values"]).reshape(shape).ravel()))
    return bn


def main(argv):
    src, dst = argv[1], argv[2]
    with open(src) as f:
        spec = json.load(f)
    bn_min = bn_from_json(spec["min"], "min")
    bn_max = bn_from_json(spec["max"], "max")
    cn = gum.CredalNet(bn_min, bn_max)
    cn.intervalToCredal()
    with open(dst, "w") as f:
        f.write(str(cn))


if __name__ == "__main__":
    main(sys.argv)
