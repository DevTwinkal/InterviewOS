/**
 * speech.js
 * Handles browser Speech Recognition and Speech Synthesis.
 */

const SpeechService = (function () {
    let recognition = null;
    let isListening = false;
    let onTranscriptCallback = null;
    let onSpeechEndCallback = null;

    // Initialize Speech Recognition
    if ('webkitSpeechRecognition' in window) {
        recognition = new webkitSpeechRecognition();
        recognition.continuous = false;
        recognition.interimResults = false;
        recognition.lang = 'en-US';

        recognition.onstart = function () {
            isListening = true;
            console.log("🎤 Speech recognition started");
        };

        recognition.onresult = function (event) {
            let finalTranscript = '';
            for (let i = event.resultIndex; i < event.results.length; ++i) {
                if (event.results[i].isFinal) {
                    finalTranscript += event.results[i][0].transcript;
                }
            }
            if (finalTranscript.trim() !== '') {
                console.log("🎤 Transcript captured:", finalTranscript);
                if (onTranscriptCallback) {
                    onTranscriptCallback(finalTranscript.trim());
                    onTranscriptCallback = null;
                }
            }
        };

        recognition.onerror = function (event) {
            console.error("🎤 Speech recognition error:", event.error);
            // On error we stop listening so the app can recover
            isListening = false;
            if (onTranscriptCallback) {
                // Return empty so the app knows we stopped
                onTranscriptCallback("");
                onTranscriptCallback = null;
            }
        };

        recognition.onend = function () {
            isListening = false;
            console.log("🎤 Speech recognition ended");
            if (onTranscriptCallback) {
                onTranscriptCallback("");
                onTranscriptCallback = null;
            }
        };
    } else {
        console.warn("Speech recognition not supported in this browser. Use Chrome/Edge.");
    }

    return {
        /**
         * Starts listening for user speech.
         * @param {Function} callback - Called with the final string transcript when finished.
         */
        startListening: function (callback) {
            if (!recognition) return;
            onTranscriptCallback = callback;
            try {
                recognition.start();
            } catch (e) {
                console.warn("Recognition already started or error:", e);
            }
        },

        stopListening: function () {
            if (recognition && isListening) {
                recognition.stop();
            }
        },

        /**
         * Speaks a text string aloud.
         * @param {string} text - The text to synthesize.
         * @param {Function} onEnd - Called when synthesis completes.
         */
        speak: function (text, onEnd) {
            if (!('speechSynthesis' in window)) {
                if (onEnd) onEnd();
                return;
            }

            // Cancel any ongoing speech
            window.speechSynthesis.cancel();

            const utterance = new SpeechSynthesisUtterance(text);

            // Critical fix: store utterance globally so Chrome's garbage collector doesn't destroy it before onend fires
            window.__speechSynthesisUtteranceHack = utterance;

            utterance.rate = 1.0;
            utterance.pitch = 1.0;
            utterance.lang = 'en-US';

            const voices = window.speechSynthesis.getVoices();
            if (voices.length > 0) {
                // Try to favor an English voice, default to first available
                utterance.voice = voices.find(v => v.lang.startsWith('en')) || voices[0];
            }

            let hasFinished = false;
            const finish = () => {
                if (hasFinished) return;
                hasFinished = true;
                console.log("🔊 Speech synthesis finished.");
                if (onEnd) onEnd();
            };

            utterance.onend = finish;
            utterance.onerror = function (e) {
                console.error("🔊 Speech synthesis error:", e);
                finish();
            };

            console.log("🔊 Speaking:", text);
            window.speechSynthesis.speak(utterance);

            // Safety timeout: if onend never fires (rare browser bug), force progression after 12s
            setTimeout(finish, 12000);
        }
    };
})();

// Export to window
window.SpeechService = SpeechService;
