"""ASVOceanEnv 시각화 — 에피소드 기록과 재생 뷰어.

설계의 핵심은 **실행과 재생의 분리**다. 정책을 굴리면서 동시에 그리면 실패한 에피소드를
되감을 수 없고, 두 정책을 나란히 볼 수도 없다. 그래서 먼저 에피소드를 전부 굴려
항적·행동·보상·해양필드를 기록해 두고(`recorder`), 뷰어는 그 기록을 재생만 한다(`app`).

    record.py    기록 자료구조와 파일 형식
    recorder.py  정책을 굴려 기록 생성
    artist.py    matplotlib 그리기 (Tk 없이 단독 동작)
    app.py       Tkinter 뷰어

`app`은 Tkinter를 임포트하므로 여기서 자동으로 끌어오지 않는다. 헤드리스 환경에서
`record`/`recorder`만 쓰는 경우를 막지 않기 위해서다.
"""
from src.viz.record import EpisodeRecord, load_episode, load_index, save_episode

__all__ = ["EpisodeRecord", "load_episode", "load_index", "save_episode"]
