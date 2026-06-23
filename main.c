#include "glibformer.h"
#include <glib.h>
#include <stdio.h>

static guint
argmax (const gfloat *x, guint n)
{
    guint best_i = 0;
    gfloat best_v = x[0];
    for (guint i = 1; i < n; ++i) {
        if (x[i] > best_v) {
            best_v = x[i];
            best_i = i;
        }
    }
    return best_i;
}

int
main (void)
{
    /* Tiny demo vocabulary: map integers to human-readable labels. */
    const gchar *vocab[] = {"<bos>", "wind", "port", "starboard", "reef", "tack", "anchor", "radio"};
    guint tokens[] = {0, 1, 4, 7}; /* <bos> wind reef radio */
    const guint vocab_size = G_N_ELEMENTS (vocab);
    const guint d_model = 8;
    const guint max_seq = 8;

    g_autoptr (GlibformerModel) model = NULL;
    g_autofree gfloat *logits = NULL;
    g_autofree gfloat *last = NULL;

    model = glibformer_model_new (vocab_size, d_model, max_seq);
    glibformer_model_init_demo (model, 42);

    logits = g_new0 (gfloat, vocab_size);
    last = g_new0 (gfloat, d_model);

    glibformer_model_forward (model, tokens, G_N_ELEMENTS (tokens), logits);
    glibformer_model_dump_last (model, last);

    g_print ("input tokens: ");
    for (guint i = 0; i < G_N_ELEMENTS (tokens); ++i)
        g_print ("%s%s", vocab[tokens[i]], (i + 1 == G_N_ELEMENTS (tokens)) ? "\n" : " ");

    g_print ("\nlast hidden state:\n");
    for (guint i = 0; i < d_model; ++i)
        g_print ("  h[%u] = %+0.6f\n", i, last[i]);

    g_print ("\nlogits:\n");
    for (guint i = 0; i < vocab_size; ++i)
        g_print ("  %-10s %+0.6f\n", vocab[i], logits[i]);

    {
        guint next = argmax (logits, vocab_size);
        g_print ("\npredicted next token (argmax): %s\n", vocab[next]);
    }

    return 0;
}
