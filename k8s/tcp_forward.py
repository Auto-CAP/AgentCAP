#!/usr/bin/env python3
"""Raw TCP forwarder to a k8s NodePort (avoids kubectl port-forward SPDY drops)."""
import asyncio
import sys

LOCAL_PORT = int(sys.argv[1])
TARGET_HOST = sys.argv[2]
TARGET_PORT = int(sys.argv[3])


async def pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        while True:
            data = await reader.read(65536)
            if not data:
                break
            writer.write(data)
            await writer.drain()
    except Exception:
        pass
    finally:
        try:
            writer.close()
        except Exception:
            pass


async def handle(c_reader: asyncio.StreamReader, c_writer: asyncio.StreamWriter) -> None:
    try:
        u_reader, u_writer = await asyncio.open_connection(TARGET_HOST, TARGET_PORT)
    except Exception as exc:
        print(f"[tcpfwd] connect {TARGET_HOST}:{TARGET_PORT} failed: {exc}", flush=True)
        c_writer.close()
        return
    await asyncio.gather(pipe(c_reader, u_writer), pipe(u_reader, c_writer))


async def main() -> None:
    server = await asyncio.start_server(handle, ["127.0.0.1", "::1"], LOCAL_PORT, reuse_address=True)
    print(f"[tcpfwd] forwarding 127.0.0.1/[::1]:{LOCAL_PORT} -> {TARGET_HOST}:{TARGET_PORT}", flush=True)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    asyncio.run(main())
