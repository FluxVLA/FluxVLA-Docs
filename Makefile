SPHINXBUILD ?= sphinx-build
SITE := build/preview/FluxVLA-Docs

.PHONY: html preview
html:
	rm -rf $(SITE)
	DOC_LANG=en $(SPHINXBUILD) -q -c docs -d build/doctrees/en docs/source-en $(SITE)
	DOC_LANG=zh $(SPHINXBUILD) -q -c docs -d build/doctrees/zh docs/source-zh $(SITE)/zh
	cp -R docs/videos $(SITE)/videos
	touch $(SITE)/.nojekyll

preview: html
	python3 -m http.server 18082 --bind 127.0.0.1 --directory build/preview