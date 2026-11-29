CXX ?= g++
CXXFLAGS ?= -O2
override CXXFLAGS += -std=c++17 -Wall -Wextra -Werror
BIN := light-ai-fanout
OUT_DIR ?= .
TARGET := $(OUT_DIR)/$(BIN)
PREFIX ?= /usr/local/bin

.PHONY: all clean install

all: $(TARGET)

$(TARGET): ts_fanout.cpp ts_framing.hpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -o $@ $<

install: $(TARGET)
	install -d $(PREFIX)
	install -m 0755 $(TARGET) $(PREFIX)/$(BIN)

clean:
	rm -f $(TARGET)
