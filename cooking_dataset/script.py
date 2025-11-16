
import yt_dlp

video_id = '4Agt81MpVYg'
youtube_url = f'https://www.youtube.com/watch?v={video_id}'

# Set options for yt-dlp
ydl_opts = {
    'format': 'best',
    'outtmpl': f'{video_id}.%(ext)s',
}

with yt_dlp.YoutubeDL(ydl_opts) as ydl:
    ydl.download([youtube_url])

print(f"Video {video_id} downloaded successfully!")
