// [tachyscribe] Страница "/": форма как в whisper.cpp server (MIT); @PORT@ — порт
#pragma once
static const char * const PAGE = R"PAGE(
    <html>
    <head>
        <title>Tachyscribe</title>
        <meta charset="utf-8">
        <meta name="viewport" content="width=device-width">
        <style>
        body {
            font-family: sans-serif;
        }
        form {
            display: flex;
            flex-direction: column;
            align-items: flex-start;
        }
        label {
            margin-bottom: 0.5rem;
        }
        input, select {
            margin-bottom: 1rem;
        }
        button {
            margin-top: 1rem;
        }
        </style>
    </head>
    <body>
        <h1>Tachyscribe</h1>

        <h2>/v1/audio/transcriptions (OpenAI)</h2>
        <pre>
    curl 127.0.0.1:@PORT@/v1/audio/transcriptions -F file="@&lt;file-path&gt;"
        </pre>

        <h2>/inference (whisper.cpp)</h2>
        <pre>
    curl 127.0.0.1:@PORT@/inference -F file="@&lt;file-path&gt;" -F response_format="verbose_json"
        </pre>

        <div>
            <h2>Try it out</h2>
            <form action="/inference" method="POST" enctype="multipart/form-data">
                <label for="file">Choose an audio file:</label>
                <input type="file" id="file" name="file" accept="audio/*" required><br>

                <label for="temperature">Temperature:</label>
                <input type="number" id="temperature" name="temperature" value="0.0" step="0.01" placeholder="e.g., 0.0"><br>

                <label for="response_format">Response Format:</label>
                <select id="response_format" name="response_format">
                    <option value="verbose_json">Verbose JSON</option>
                    <option value="json">JSON</option>
                    <option value="text">Text</option>
                    <option value="srt">SRT</option>
                    <option value="vtt">VTT</option>
                </select><br>

                <button type="submit">Submit</button>
            </form>
        </div>
    </body>
    </html>
    )PAGE";
