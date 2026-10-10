"""Transfer idle comparison blocks after durable withdrawal and node acknowledgement."""
from .common import *


def acknowledgements(directory, active_attempts):
    confirmed = {}
    active = set(active_attempts)
    for path in Path(directory).glob('attempts/*/lease.json'):
        if path.parent.name in active:
            continue
        lease = read(path)
        if lease.get('state') == 'superseded' and lease.get('handoff_token'):
            confirmed[path.parent.name] = lease['handoff_token']
    return confirmed


def transition(ledger, output, bid, aid, node, states, online_nodes, epoch):
    output = Path(output)
    path = output / 'lease_handoffs' / (aid + '.json')
    lease_path = output / 'nodes' / node / 'attempts' / aid / 'lease.json'
    state = states.get(node, {})
    fresh = node in online_nodes and 0 <= epoch-state.get('epoch', 0) < 45
    if path.exists():
        intent = read(path)
        if intent['state'] == 'requeued':
            return True
        token = intent['token']
        save(lease_path, dict(until=0, state='superseded', handoff_token=token))
        accepted = (fresh and state.get('epoch', 0) > intent['requested_epoch']
                    and state.get('lease_acknowledgements', {}).get(aid) == token
                    and aid not in state.get('active_attempts', []))
        if accepted:
            ledger.requeue(bid, dict(reason='memory_idle_handoff', prior_attempt=aid, acknowledgement=token))
            save(path, dict(**{k:v for k,v in intent.items() if k not in ('state','at')}, state='requeued', at=now(),
                            acknowledgement_epoch=state['epoch']))
            return True
        return fresh
    alternatives = [name for name in online_nodes if name != node
        and 0 <= epoch-states.get(name, {}).get('epoch', 0) < 45
        and not states.get(name, {}).get('memory_paused', True)
        and states[name].get('available_gib', 0) >= 4+1.3*max(.1, states[name].get('peak_worker_gib', .25))]
    idle = (fresh and state.get('memory_paused') and state.get('active') == 0
            and state.get('workers') == 0 and aid not in state.get('active_attempts', []))
    created = ledger.db.execute('SELECT created FROM attempts WHERE id=?', (aid,)).fetchone()
    if idle and alternatives and created and epoch-created[0] >= 120:
        token = digest([aid, 'memory_idle_handoff', epoch])
        save(path, dict(state='withdraw_requested', requested_epoch=epoch, at=now(), token=token,
                        block=bid, attempt=aid, node=node, alternatives=alternatives))
        save(lease_path, dict(until=0, state='superseded', handoff_token=token))
        return True
    return False
