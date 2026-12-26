"""Destructive only to the fresh world created here. Run against a dedicated FastNomas process."""
import argparse
import json
import subprocess
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8007)
    parser.add_argument('--key-file', type=Path)
    args = parser.parse_args()
    root = f'http://127.0.0.1:{args.port}'
    auth = {'Authorization': 'Bearer ' + args.key_file.read_text().strip()} if args.key_file else {}

    def request(path, fields=None, *, method=None, status=200, headers=None, raw=False):
        data = json.dumps(fields).encode() if fields is not None else None
        request_headers = {'Content-Type': 'application/json', **(auth if headers is None else headers)}
        req = Request(root + path, data=data, headers=request_headers, method=method)
        try:
            with urlopen(req, timeout=30) as response:
                assert response.status == status, (path, response.status, status)
                body = response.read()
                return body if raw else json.loads(body)
        except HTTPError as exc:
            assert exc.code == status, (path, exc.code, status)
            return None

    if args.key_file:
        request('/health', status=401, headers={})
    request('/v1/worlds', {'prompt': 'lake'}, status=403, headers={**auth, 'Origin': 'https://invalid.invalid'})
    assert b'FastNomas' in request('/demo', raw=True)
    assert request('/v1/plugin')['engine'] == 'fastnomas'
    assert request('/health')['status'] == 'ready'
    for bad in [{'width': 99}, {'seed': 2**31}, {'height': 1280, 'width': 1280},
                {'steps': 0}, {'prompt': ''}, {'image': '/etc/hosts'}, {'width': 64.5}]:
        request('/v1/worlds', {'prompt': 'sunrise', **bad}, status=400)

    def wait(job, expected):
        end = time.monotonic() + 240
        last = 0
        while time.monotonic() < end:
            info = request(job, headers={**auth, 'X-FastPlugin-Wait': '1'})
            assert last <= info['progress'] <= 100
            last = info['progress']
            if info['status'] in ('completed', 'cancelled', 'failed'):
                assert info['status'] == expected, info
                return info
        raise TimeoutError()

    initial = {'prompt': 'A winding river near a small pine forest at dawn.', 'seed': 794}
    world = request('/v1/worlds', initial, status=202)
    path = '/v1/worlds/' + world['id']
    try:
        request('/v1/worlds', initial, status=429)
        job = '/v1/videos/' + world['current_job']
        request(path + '/actions', {'action': 'forward'}, status=409)
        data = wait(job, 'completed')
        assert data['action'] == 'stay' and data['frames'] == 20 and data['seed'] == 794
        request(path + '/actions', {'action': 'teleport'}, status=400)
        for i, command in enumerate([{'action': 'forward'}, {'action': 'look_left'},
                                     {'action': 'follow_prompt', 'prompt': 'A river in the last light of sunset.'}], 2):
            item = request(path + '/actions', command, status=202)
            job = '/v1/videos/' + item['id']
            info = wait(job, 'completed')
            assert info['world_id'] == world['id'] and info['action'] == command['action']
            assert info['start_frame'] == 20*(i-1) and info['segment_index'] == i
            mp4 = request(job + '/content', raw=True)
            assert mp4[4:8] == b'ftyp'
            subprocess.run(['ffmpeg', '-v', 'error', '-xerror', '-i', 'pipe:0', '-f', 'null', '-'],
                           input=mp4, check=True)
        check = request(path)
        assert check['generated_frames'] == check['model_frames'] == 80
    finally:
        request(path, method='DELETE')
    request(path, status=404)

    fresh = request('/v1/worlds', {**initial, 'steps': 32}, status=202)
    job = '/v1/videos/' + fresh['current_job']
    request(job + '/cancel', {})
    wait(job, 'cancelled')
    request(job + '/content', status=409)
    request('/v1/worlds/' + fresh['id'], status=404)
    print('PASS   auth, validation, ordering, live edit, MP4, cancellation and deletion')


if __name__ == '__main__':
    main()
