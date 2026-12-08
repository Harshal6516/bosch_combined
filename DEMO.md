# LogPulse demo

Numbers are not written here on purpose: the dashboard computes every one of them from the data, so read them off the
screen.

## Start
    cd pipeline
    docker compose --env-file ../.env up -d
    cd .. && python agents/run_demo.py --publish      # do this before the talk, not during it
    python scripts/check_stack.py                     # everything answering?

Dashboard: http://127.0.0.1:8000 . Kibana: http://127.0.0.1:5601 .

Slides: `python make_slides.py` after the run writes `LogPulse.pptx` (8 slides) from the same results. Rebuild it after
any new run.

## Five-minute path
1. **Workflow strip.** One box per agent, with what it produced in the last run.
2. **BGL > Rack Detector.** Every method graded the same way, including random alerts and a plain error-count rule.
   Read out the note under the table, including where our method is no better than the simple rule.
   Then **Why BGL early warning is hard**: most failures leave nothing on their rack beforehand.
3. **BGL > Incidents.** Pick an incident that spans many racks and shares one address. Show the evidence graph and the
   cited lines. When the card says the servers alarmed together, do not say which failed first.
4. **OpenStack > Timing Agent.** Slow VM boot steps, warned while the VM is still booting, compared with error-spike and
   Isolation Forest methods.
5. **End to end > Replay.** The lab run. Say what it is: our own toy service in a container, faults triggered on purpose.
6. **Ask the Logs.** "Why is CPU high?", "What failed first?", "Which service is risky?", "What action should be taken
   next?"

## Limits to say out loud
- The real BGL forecast model is weak. Its precision is shown on the Risk Forecast card.
- The OpenStack result is a demo result on very few failures (read the 95% interval off the panel), and its gate sizes
  were set by hand.
- The BGL, HDFS and OpenStack logs have no root-cause labels, so root-cause candidates are not scored.
- CPU and memory early warning is measured only on the lab service.
- Everything is replayed history on one laptop, not a live production system.
- Causes and actions come from a rule list (`agents/causes.json`, `agents/recommend.py`). A person decides; nothing is
  executed.
