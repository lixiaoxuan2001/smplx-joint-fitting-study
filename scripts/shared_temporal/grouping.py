import json
import re
from pathlib import Path

import numpy as np

out = Path("shared_temporal")
names = ["SceneEgo", "EgoWholeBody", "EgoPW", "UnrealEgo-RW", "EgoFishBody"]


def groups(name):
    z = np.load("EgoSMPLX_annotations/" + name + "/humandata.npz", allow_pickle=True)
    if name == "EgoPW":
        p = z["image_path"]
        subject = [x.split("/")[-4].removesuffix("_new") for x in p]
        track = ["/".join(x.split("/")[-4:-2]) for x in p]
        frame = np.array([int(re.findall(r"\d+", x.split("/")[-1])[-1]) for x in p])
    else:
        frame = z["frame_index"].astype(np.int64)
        if name == "SceneEgo":
            track = z["sequence"]
            subject = [re.sub(r"\d+$", "", s) for s in track]
        elif name == "EgoWholeBody":
            subject = z["subject"]
            track = [s + "/" + a for s, a in zip(subject, z["action"])]
        elif name == "UnrealEgo-RW":
            subject = [s.split("/")[-2] for s in z["source_sequence"]]
            track = [
                s + "/" + side
                for s, side in zip(z["source_sequence"], z["camera_side"])
            ]
        else:
            assert name == "EgoFishBody"
            track = [s + "/" + a for s, a in zip(z["task_path"], z["episode_id"])]
            subject = ["same_template"] * len(frame)
    labels, pid = np.unique(subject, return_inverse=True)
    tracks, tid = np.unique(track, return_inverse=True)
    n = len(pid)
    perm = np.lexsort((frame, tid, pid))
    diff = np.diff(frame[perm])
    same = np.diff(tid[perm]) == 0
    assert not (same & (np.diff(pid[perm]) != 0)).any()
    assert not (same & (diff <= 0)).any()
    links = same & (diff == 1)
    center = np.flatnonzero(links[:-1] & links[1:]) + 1
    assert (
        len(np.unique(perm)) == n
        and (pid[perm[center - 1]] == pid[perm[center + 1]]).all()
    )
    meta = dict(
        N=n,
        people=len(labels),
        tracks=len(tracks),
        gaps=int((same & ~links).sum()),
        runs=int(n - links.sum()),
        triplets=len(center),
        frames_per_person=np.bincount(pid).tolist(),
    )
    print(name, meta, flush=True)
    np.savez(
        out / (name + "_index.npz"),
        pid=pid,
        tid=tid,
        frame=frame,
        perm=perm,
        center=center,
    )
    return meta


if __name__ == "__main__":
    (out / "groups.json").write_text(
        json.dumps({name: groups(name) for name in names}, indent=2)
    )
