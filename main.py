import json
import sys
from pathlib import Path
from src.data import(
  load_data,
  check_file_presence,
  check_schema,
  check_types,
  check_finite,
  check_row_count,
  check_fraud_rate,
  check_time_range_order,
  check_amount_distribution,
  check_temporal_split
)
from src.model import train_baseline

PROJECT_ROOT = Path(__file__).resolve().parent

def handle_request(request):
  action = request.get("action")
  check = request.get("check")
  data_path = Path(request.get("data_path", "creditcard.csv"))

  if not data_path.is_absolute():
    data_path = PROJECT_ROOT / data_path

  if action == "validate":
    if check == "file_presence" : 
      return check_file_presence(data_path)

    df = load_data(data_path, request.get("member"))
    
    if check == "schema" :
      return check_schema(df)

    if check == "types":
      return check_types(df)
    
    if check == "finite":
      return check_finite(df)
    
    if check == "row_count":
      return check_row_count(df)
    
    if check == "fraud_rate":
      return check_fraud_rate(df)
    
    if check == "time_range_order":
      return check_time_range_order(df)
    
    if check == "amount_distribution":
      return check_amount_distribution(df)
    
    if check == "temporal_split":
      return check_temporal_split(df)
    
    return {
      "error": "Unknown validation check"}

  if action == "baseline" : 
    df = load_data(data_path, request.get("member"))
    return train_baseline(df)

  return{
    "error" : "Unknown action"
  }

def main():
  request = json.load(sys.stdin)
  result = handle_request(request)
  print(json.dumps(result, allow_nan=False, separators=(",", ":")))

if __name__ == "__main__":
  main()