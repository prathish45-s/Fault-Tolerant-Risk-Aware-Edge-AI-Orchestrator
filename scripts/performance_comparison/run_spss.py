"""Execute the generated syntax with IBM SPSS Statistics 26's bundled Python."""

import argparse
import os

import spss


def quote(path):
    return os.path.abspath(path).replace("\\", "/").replace("'", "''")


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("directory")
args = parser.parse_args()
syntax = os.path.join(args.directory, "proposed_analysis.sps")
output = os.path.join(args.directory, "proposed_analysis.spv")
if os.path.exists(output):
    raise RuntimeError("Choose an output directory without existing SPSS output")

print("Starting IBM SPSS Statistics", flush=True)
spss.StartSPSS()
try:
    spss.Submit("OMS /DESTINATION FORMAT=SPV OUTFILE='{}' VIEWER=NO.".format(quote(output)))
    print("Submitting the analysis syntax", flush=True)
    with open(syntax, encoding="utf-8") as handle:
        spss.Submit(handle.read())
    spss.Submit("OMSEND.")
    print("Finished writing SPSS output", flush=True)
finally:
    spss.StopSPSS()

if not os.path.isfile(output) or os.path.getsize(output) == 0:
    raise RuntimeError("SPSS did not write an output file")
