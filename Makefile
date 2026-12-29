.PHONY: doctor test web-demo ios-build ios-deploy ios-deploy-free

TEAM ?= $(DEVELOPMENT_TEAM)
BUNDLE_ID ?= com.mingsheng.app

doctor:
	@./scripts/doctor.sh

test:
	@pytest -v backend/tests/test_backend.py

web-demo:
	@./scripts/web_demo.sh

ios-build:
	@./scripts/build_ios.sh $(if $(TEAM),--team $(TEAM),) --bundle-id "$(BUNDLE_ID)"

ios-deploy:
	@if [ -z "$(TEAM)" ]; then \
		echo "Usage: make ios-deploy TEAM=<APPLE_TEAM_ID> [BUNDLE_ID=com.yourname.mingsheng]"; exit 1; \
	fi
	@./scripts/build_ios.sh --team "$(TEAM)" --bundle-id "$(BUNDLE_ID)" --install

ios-deploy-free:
	@if [ -z "$(TEAM)" ]; then \
		echo "Usage: make ios-deploy-free TEAM=<PERSONAL_TEAM_ID> BUNDLE_ID=com.yourname.mingsheng"; exit 1; \
	fi
	@./scripts/build_ios.sh --team "$(TEAM)" --bundle-id "$(BUNDLE_ID)" --personal-team --install
