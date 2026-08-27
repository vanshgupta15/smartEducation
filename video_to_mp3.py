# Converts the videos to mp3

import os
import subprocess

files = os.listdir("videos")
print(files)

# for file in files :
#   print(file)
#   tutorial_number = file.split(" [")[0].split(" #")[1]

ffmpeg = r"C:\Users\KIIT\Downloads\ffmpeg-master-latest-win64-gpl-shared\ffmpeg-master-latest-win64-gpl-shared\bin\ffmpeg.exe"

for file_number, file in enumerate(files, start=1):
    file_name = file.split(".")[0]
    print(file_number, file_name)
    subprocess.run(["ffmpeg", "-i",f"videos/{file}", f"audios/{file_number}_{file_name}.mp3"])