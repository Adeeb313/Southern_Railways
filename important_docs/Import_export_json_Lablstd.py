import requests, json, time
from collections import Counter
import urllib3
urllib3.disable_warnings()

URL = "https://35.200.137.198:8445"   # if it fails, try http://
TOKEN = "dde0acd33da8de1d3965daea78926faf87ad94a8"
PROJECT = 2
PAGE_SIZE = 50                         # make it 20 if you still get errors

headers = {"Authorization": f"Token {TOKEN}"}
all_tasks, counter, page = [], Counter(), 1

while True:
    for attempt in range(5):           # retry 5 times on gateway error
        try:
            r = requests.get(f"{URL}/api/tasks",
                params={"project": PROJECT, "page": page,
                        "page_size": PAGE_SIZE, "fields": "all"},
                headers=headers, verify=False, timeout=180)
            if r.status_code == 200:
                break
            print(f"Page {page}: status {r.status_code}, retrying...")
        except Exception as e:
            print(f"Page {page}: {e}, retrying...")
        time.sleep(5)
    else:
        print("Failed on page", page); break

    tasks = r.json().get("tasks", [])
    if not tasks:
        break
    all_tasks += tasks
    for t in tasks:
        for ann in t.get("annotations", []):
            if ann.get("was_cancelled"):
                continue
            for res in ann["result"]:
                counter.update(res["value"].get("polygonlabels", []))
    print(f"Page {page} done, total tasks: {len(all_tasks)}")
    page += 1

json.dump(all_tasks, open("export.json", "w"))
print("\nSaved export.json with", len(all_tasks), "tasks\n")
for cls, n in counter.most_common():
    print(cls, n)