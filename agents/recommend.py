"""Preventive actions with their reason, urgency and honesty labels. Rule-based: nothing here is executed automatically.
Cause knowledge comes from causes.json (matched on the cited log lines); generic actions come from what drove the risk.
"""
# HANDOVER IN: the cause rules (causes.json) matched against cited log lines.
import explain as X

# per cause category: (type, action, expected effect). Effects are qualitative: nothing here has been measured.
# Playbook 1: actions chosen by the CAUSE seen in the log text.
BY_CATEGORY = {
    # Memory faults: stop new jobs landing on the node.
    "hardware or application memory": [("drain node", "Stop scheduling new jobs on the affected node and run memory diagnostics", "New jobs avoid a node that may be failing")],
    # Crashed node: drain, then reboot or replace.
    "node crash": [("drain node", "Drain the node, then reboot or replace it", "Stops further jobs from failing on it")],
    # Hardware fault: take it out of service.
    "hardware": [("drain node", "Take the node out of service and run hardware diagnostics", "Avoids crashes or wrong results from faulty hardware")],
    # Network fault: check the link and I/O node.
    "network": [("investigate", "Check the link and the I/O node before more compute nodes disconnect", "Catches a failing link early")],
    # Storage or network on an HDFS DataNode.
    "network or storage": [("investigate", "Check the DataNode's disk and network; move replicas away if it keeps failing", "Reads stop depending on a weak node")],
    # Missing or broken instance disk files.
    "storage": [("fix config", "Verify the instance disk files exist and reconcile the instance list with the hypervisor", "The periodic cache job can finish again")],
    # Image cache clean-up noise.
    "storage housekeeping": [("fix config", "Review image cache cleanup settings", "Less disk waste and a quieter log")],
    # Out of capacity: add resources.
    "capacity": [("scale out", "Add compute capacity or free resources before new VMs are refused", "New requests have somewhere to run")],
    # Database connections: check the pool before restarting.
    "database": [("restart service", "Check database connections and pool size; restart the API service only if the pool is stuck", "API requests reach the database again")],
    # Hypervisor library problems.
    "virtualisation": [("restart service", "Check libvirt on the host and restart the compute service if it is stuck", "VMs can be started again")],
    # A job started with a wrong path.
    "application configuration": [("fix config", "Fix the job's program or directory path before resubmitting", "The job can start")],
    # Access control problem.
    "security (access control)": [("investigate", "Confirm the account should have this access; correct permissions or alert security", "Closes a misconfiguration or flags misuse")],
    # Failed sign-ins.
    "security (authentication)": [("investigate", "Review failed sign-ins by source and lock the source if hostile", "Limits password guessing")],
    # Slow VM boot, from the OpenStack Timing Agent.
    "slow boot": [("investigate", "Check the compute host's disk, image cache and hypervisor around that boot", "Finds what is slowing VM starts")],
    # Hypervisor and database disagree about which VMs exist.
    "state drift": [("investigate", "Compare the hypervisor's VM list with the database and clean up orphans", "Capacity figures become correct")],
}
# Playbook 2: actions chosen by what DROVE the risk, used when the cause is unclear.
BY_DRIVER = {
    # Errors climbing now.
    "rising errors": ("investigate", "Look at this server now, while its errors are rising", "Time to act before users are affected"),
    # Errors seen recently.
    "recent errors": ("investigate", "Review this server's recent errors and watch it over the next windows", "A repeat is noticed early"),
    # CPU or memory pressure.
    "cpu or memory": ("scale out", "Move load off this host or add capacity before it saturates", "Keeps response times from degrading"),
    # Memory growing steadily (a leak).
    "memory growth": ("restart service", "Restart the service in a controlled way before memory runs out, then find the leak", "Avoids an unplanned out-of-memory kill"),
    # Requests getting slower.
    "response time": ("scale out", "Add API workers or shed load, and check the database connection pool", "Requests stop queueing"),
    # Boot step overdue.
    "slow boot": ("investigate", "Watch the next VM starts on this host for the same slow step", "A second slow boot is caught at once"),
    # Error count high.
    "error count": ("investigate", "Inspect this service's error messages and restart it if they keep climbing", "Stops the failure spreading to other services"),
}


# Name the driver from a model's most influential feature names.
def driver_of(features):
    # Join them for a simple text test.
    text = " ".join(features)
    # Latency first, then CPU or memory, then errors, else "recent errors".
    return "response time" if "latency" in features[0] else "cpu or memory" if features[0].startswith(("cpu", "mem")) else \
        "error count" if "errors" in text else "recent errors"


# THE AGENT'S ONLY ENTRY POINT. Called by Correlation (incidents) and Prediction (forecasts).
def recommend(evidence, driver="recent errors", probability=None, category=None, level="Medium", basis=None):
    """-> up to 3 actions, each with why, urgency, expected effect, confidence and what we do not know."""
    # Best matching cause rule found so far.
    rule = None
    # Look at every cited log line.
    for e in evidence:
        # Does any rule recognise it?
        r = X.rule_for(e.get("text", ""))
        # Keep the heaviest rule; zero-weight rules are noise.
        if r and r["weight"] > 0 and (rule is None or r["weight"] > rule["weight"]):
            # Remember it and the line that matched.
            rule, line = r, e
    # Turn severity into urgency.
    urgency = {"High": "now", "Medium": "today", "Low": "when convenient"}[level]
    # Say where the confidence comes from: a stated basis, a model probability, or an unvalidated rule.
    risk = basis or ("trend rule (not validated)" if probability is None else f"model risk {probability:.0%}")
    # Actions to return.
    out = []
    # The caller's category wins; otherwise use the matched rule's.
    cat = category or (rule["category"] if rule else None)
    # Cause-based actions first.
    for kind, text, effect in BY_CATEGORY.get(cat, []):
        # Explain why in terms of the matched message.
        why = f"The recent log lines match a '{cat}' pattern: {rule['issue'].lower()}." if rule else f"The incident looks like '{cat}'."
        # Every action carries type, text, why, urgency and expected effect.
        out.append(dict(type=kind, action=text, why=why, urgency=urgency, expected_effect=effect,
                        # And its confidence.
                        confidence=f"{risk}; cause from a known message pattern",
                        # And what is NOT known. Nothing is executed automatically.
                        unknown="The root cause is not proven; confirm on the machine before acting."))
    # Then one action based on the risk driver.
    kind, text, effect = BY_DRIVER[driver]
    # Same fields as above.
    out.append(dict(type=kind, action=text, why=f"The risk is driven by {driver}.", urgency=urgency, expected_effect=effect,
                    # Say plainly that no recovery time has been measured.
                    confidence=risk, unknown="No recovery time is given: we have not measured one."))
    # At most three actions, so the on-call engineer is not flooded.
    return out[:3]
