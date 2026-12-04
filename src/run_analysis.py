import json
from ltp_analysis import analyze_ltp

result = analyze_ltp("data/ltp_sample.csv")

print(json.dumps(result, indent=4))
