"""Write a copy of an LCN set with the chain-graph flag of lcn_chain_graph.

The lcn_chain_graph generator treats every sentence whose phi has two or more
atoms as undirected (tau = True) but, before its icml-benchmarks branch, wrote
no flag; this repo parses a missing flag as tau = False, so its files read as
DAG-structured here. This tool appends "; True" to every sentence with a
multi-atom phi that carries no flag, giving the generator's intended chain
graph (as benchmarks/chain_graph_tau did for benchmarks/chain_graph).

    python tools/add_tau_flags.py benchmarks/chain_graph /tmp/chain_graph_tau
"""
import glob
import os
import re
import shutil
import sys

_SENT = re.compile(r"^(\s*[^#:\s][^:]*:\s*[^P]*P\()(?P<body>.*)\)(?P<rest>[^)]*)$")
_OPS = {"and", "or", "xor", "nand", "not"}


def _phi_atoms(body):
    phi = body.split("|", 1)[0]
    toks = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", phi)
    return {t for t in toks if t.lower() not in _OPS}


def convert(line):
    if line.lstrip().startswith("#") or ";" in line or "P(" not in line:
        return line, False
    m = _SENT.match(line.rstrip("\n"))
    if not m or len(_phi_atoms(m.group("body"))) < 2:
        return line, False
    return line.rstrip("\n") + " ; True\n", True


def main(src, dst):
    os.makedirs(dst, exist_ok=True)
    n_files = n_lines = 0
    for path in sorted(glob.glob(os.path.join(src, "*.lcn"))):
        out = ["# tau = True added to every multi-atom phi (lcn_chain_graph's "
               "structure semantics)\n"]
        with open(path) as f:
            for line in f:
                new, changed = convert(line)
                out.append(new)
                n_lines += changed
        with open(os.path.join(dst, os.path.basename(path)), "w") as f:
            f.writelines(out)
        n_files += 1
        side = os.path.splitext(path)[0] + ".evidence.json"
        if os.path.exists(side):
            shutil.copy(side, dst)
    print(f"{n_files} file(s), {n_lines} sentence(s) flagged -> {dst}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
