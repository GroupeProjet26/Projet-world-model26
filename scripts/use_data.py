from check_data import *
import matplotlib.pyplot as plt
import os

if "plots" not in os.listdir():
    os.mkdir("./plots")


def count_score(rewards):
    res = 0
    for f in rewards:
        res += f
    return res  

def initData():
    path = choose_episode()
    if path is None:
        return 1

    if not path.is_file():
        print(f"Fichier introuvable : {path}")
        return 2

    with np.load(path, allow_pickle=False) as data:
        #print(data) #Le fichier npz avec path et les cles (observations, actions,etc)
        needed = {"observations", "actions", "rewards"}
        missing = needed.difference(data.files)
        if missing:
            print(f"Fichier incomplet : champs manquants {sorted(missing)}")
            return 3
        observations = data["observations"] # img 96x96 des actions realisees pendant la partie
        actions = data["actions"] # liste avec toutes les actions [steering, accelerating, braking]
        rewards = data["rewards"] # liste avec les rewards, soit -0,1 soit un chiffre comme 3
        terminated = data["terminated"] if "terminated" in data else None #liste avec len(action) qui contient false jusqu'a la toute derniere action
        truncated = data["truncated"] if "truncated" in data else None
        obs_offsets = data["obs_offsets"] if "obs_offsets" in data else None
        action_offsets = data["action_offsets"] if "action_offsets" in data else None
    return observations, actions, rewards, terminated, truncated, obs_offsets, action_offsets

observations, actions, rewards, terminated, truncated, obs_offsets, action_offsets = initData()

def getStatsIntoPng(actions):
    steer=[]
    gas=[]
    brake=[]
    for i in range(len(actions)):
        steer.append(actions[i][0])
        gas.append(actions[i][1])            
        brake.append(actions[i][2])

    plt.plot(steer)
    plt.ylabel("steer value (-1 = gauche | 1 = droite)")
    plt.xlabel("over time")
    plt.savefig('./plots/steer.png')
    plt.clf()

    plt.plot(gas)
    plt.ylabel("gas value")
    plt.xlabel("over time")
    plt.savefig('./plots/gas.png')
    plt.clf()

    plt.plot(brake)
    plt.ylabel("brake value")
    plt.xlabel("over time")
    plt.savefig('./plots/brake.png')
    plt.clf()

    print("Done ! (check /plots)")

    return 0

getStatsIntoPng(actions)