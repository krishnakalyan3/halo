# Note to the organizers

A quick note on my opt-mistral submission (GitHub: @krishnakalyan3).

My submission is the `work` branch of my public fork, krishnakalyan3/halo, at commit 86d7a155, pushed at 07:44 UTC on Dec 14, before the cutoff. That is the commit that was in place at the cutoff.

Two things I want to flag:

1. **Writeup location.** Lovable was not working for me near the deadline, so the writeup is on a HuggingFace Space instead: https://huggingface.co/spaces/krishnakalyan3/halo-opt-mistral-tokenization. That URL is in `competition/submission.yaml` in the judged commit. Around the cutoff I also added a section to the writeup describing my B300 training-step work.

2. **Late pushes after the cutoff.** At the cutoff, `work` was at commit 86d7a155, the tokenization entry. Shortly after the cutoff (from 08:00 UTC) I merged my B300 training-step work into the same code and pushed it, first as a separate branch `opt-mistral-combined` and then to `work` itself, in both my private repo and my public fork. The combined code has not been measured as a combination. The commit that was on `work` at the cutoff is 86d7a155.

Sorry for the late pushes. I'm happy to reset `work` to 86d7a155 or delete the extra branch if you prefer.

Krishna
